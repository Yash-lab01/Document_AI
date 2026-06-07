"""
OCR Service — Text extraction from PDF pages.
Uses PyMuPDF for native PDFs, PaddleOCR for scanned documents.
"""
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional

from backend.config import EXTRACTED_DIR


def extract_text_from_pdf(file_path: str) -> dict:
    """
    Extract text and images from a PDF file.
    Returns dict with page-level text and image paths.
    
    Auto-detects: if PyMuPDF returns minimal text, falls back to OCR.
    """
    doc = fitz.open(file_path)
    result = {
        "page_count": len(doc),
        "pages": [],
        "images": []
    }

    for page_num in range(len(doc)):
        page = doc[page_num]

        # Try native text extraction first
        text = page.get_text("text").strip()

        # If minimal text found, page might be scanned — flag for OCR
        needs_ocr = len(text) < 50

        page_data = {
            "page_number": page_num + 1,
            "text": text,
            "needs_ocr": needs_ocr
        }
        result["pages"].append(page_data)

        # Extract embedded images
        image_list = page.get_images(full=True)
        for img_idx, img_info in enumerate(image_list):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]

                img_filename = f"doc_page{page_num + 1}_img{img_idx + 1}.{image_ext}"
                img_path = EXTRACTED_DIR / img_filename

                with open(img_path, "wb") as f:
                    f.write(image_bytes)

                result["images"].append({
                    "page_number": page_num + 1,
                    "image_path": str(img_path),
                    "caption": None
                })
            except Exception:
                continue

    doc.close()
    return result


_paddle_ocr = None

def get_paddle_ocr():
    """Lazy load and cache PaddleOCR singleton."""
    global _paddle_ocr
    if _paddle_ocr is None:
        try:
            from paddleocr import PaddleOCR
            _paddle_ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        except ImportError:
            pass
    return _paddle_ocr


def run_ocr_on_page(file_path: str, page_number: int) -> str:
    """
    Run PaddleOCR on a specific page (rendered as image).
    page_number is 1-indexed.
    """
    ocr = get_paddle_ocr()
    if ocr is None:
        # Fallback to Tesseract
        return _run_tesseract_on_page(file_path, page_number)

    # Render page as image
    page_image = render_page_as_image(file_path, page_number)
    if page_image is None:
        return ""

    img_array = np.array(page_image)
    results = ocr.ocr(img_array, cls=True)

    if not results or not results[0]:
        return ""

    # Extract text lines
    lines = []
    for line in results[0]:
        text = line[1][0]
        lines.append(text)

    return "\n".join(lines)


def _run_tesseract_on_page(file_path: str, page_number: int) -> str:
    """Fallback OCR using Tesseract."""
    try:
        import pytesseract
        page_image = render_page_as_image(file_path, page_number)
        if page_image is None:
            return ""
        return pytesseract.image_to_string(page_image)
    except Exception:
        return ""


def render_page_as_image(file_path: str, page_number: int, dpi: int = 200) -> Optional[Image.Image]:
    """Render a PDF page as a PIL Image. page_number is 1-indexed."""
    try:
        doc = fitz.open(file_path)
        page = doc[page_number - 1]
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img
    except Exception:
        return None


def render_all_pages_as_images(file_path: str, dpi: int = 200) -> list[Image.Image]:
    """Render all PDF pages as PIL Images."""
    doc = fitz.open(file_path)
    images = []
    for page_num in range(len(doc)):
        img = render_page_as_image(file_path, page_num + 1, dpi)
        if img:
            images.append(img)
    doc.close()
    return images
