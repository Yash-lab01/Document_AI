"""
Document Processing Pipeline — Orchestrates the full processing flow.

Pipeline: Upload → TF Classify → TF Layout Analyze → TF Enhance (if needed) →
          OCR → Chunk → Embed → Extract Fields → Store Results
"""
import time
from datetime import datetime
from sqlalchemy.orm import Session

from backend.models.database import (
    Document, DocumentChunk, PageLayout, ExtractedImage, ProcessingMetric
)
from backend.services.ocr_service import (
    extract_text_from_pdf, run_ocr_on_page, render_page_as_image
)
from backend.services.tf_models import (
    classify_document, analyze_page_layout, assess_quality, enhance_page
)
from backend.services.chunking_service import chunk_document_pages
from backend.services.embedding_service import store_embeddings
from backend.services.extraction_service import extract_fields


def process_document_pipeline(document_id: int, file_path: str, db: Session):
    """
    Full document processing pipeline.
    Called after upload — runs all TF models + OCR + embeddings.
    """
    metrics = ProcessingMetric(document_id=document_id)
    pipeline_start = time.time()

    # =========================================================
    # Step 1: Basic PDF text and image extraction
    # =========================================================
    pdf_data = extract_text_from_pdf(file_path)

    # Update page count
    doc = db.query(Document).filter(Document.id == document_id).first()
    doc.page_count = pdf_data["page_count"]

    # Save extracted images to MySQL
    for img_info in pdf_data["images"]:
        ext_img = ExtractedImage(
            document_id=document_id,
            image_path=img_info["image_path"],
            page_number=img_info["page_number"],
            caption=img_info.get("caption")
        )
        db.add(ext_img)

    # =========================================================
    # Step 2: TF Document Classification (first page)
    # =========================================================
    classify_start = time.time()
    first_page_img = render_page_as_image(file_path, page_number=1)

    if first_page_img:
        doc_type, confidence = classify_document(first_page_img)
        doc.doc_type = doc_type
        doc.doc_type_confidence = confidence
    else:
        doc.doc_type = "other"
        doc.doc_type_confidence = 0.0

    metrics.classification_time_ms = (time.time() - classify_start) * 1000

    # =========================================================
    # Step 3: TF Layout Analysis (per page)
    # =========================================================
    layout_start = time.time()
    all_page_texts = []

    for page_info in pdf_data["pages"]:
        page_num = page_info["page_number"]
        page_img = render_page_as_image(file_path, page_number=page_num)

        if page_img is None:
            # Use whatever text we got from PyMuPDF
            if page_info["text"]:
                all_page_texts.append({
                    "page_number": page_num,
                    "text": page_info["text"],
                    "region_type": "text_block"
                })
            continue

        # Run layout analysis
        regions = analyze_page_layout(page_img)

        # Save layout results to MySQL
        for region in regions:
            layout = PageLayout(
                document_id=document_id,
                page_number=page_num,
                region_type=region["region_type"],
                bbox_x1=region["bbox"][0],
                bbox_y1=region["bbox"][1],
                bbox_x2=region["bbox"][2],
                bbox_y2=region["bbox"][3],
                confidence=region["confidence"]
            )
            db.add(layout)

        # =========================================================
        # Step 4: Quality Assessment + TF Enhancement (if needed)
        # =========================================================
        page_text = page_info["text"]
        if page_info["needs_ocr"]:
            # Check quality and enhance if needed
            quality_score = assess_quality(page_img)

            if quality_score < 0.4:
                # Poor quality — enhance before OCR
                page_img = enhance_page(page_img)
                metrics.enhancement_applied = True

            # Run OCR on the (possibly enhanced) page
            page_text = run_ocr_on_page(file_path, page_num)

        # Collect text per region type
        has_text_regions = any(r["region_type"] == "text_block" for r in regions)
        if page_text:
            all_page_texts.append({
                "page_number": page_num,
                "text": page_text,
                "region_type": "text_block"
            })

    metrics.layout_analysis_time_ms = (time.time() - layout_start) * 1000

    # =========================================================
    # Step 5: Text Chunking
    # =========================================================
    chunks = chunk_document_pages(all_page_texts)
    metrics.total_chunks = len(chunks)

    # =========================================================
    # Step 6: Embedding Generation + ChromaDB Storage
    # =========================================================
    chromadb_ids = store_embeddings(document_id, chunks)

    # Save chunks to MySQL (with ChromaDB references)
    for i, chunk in enumerate(chunks):
        db_chunk = DocumentChunk(
            document_id=document_id,
            chunk_index=chunk["chunk_index"],
            chunk_text=chunk["chunk_text"],
            page_number=chunk.get("page_number"),
            region_type=chunk.get("region_type", "text_block"),
            chromadb_id=chromadb_ids[i] if i < len(chromadb_ids) else None
        )
        db.add(db_chunk)

    # =========================================================
    # Step 7: Smart Field Extraction (based on classification)
    # =========================================================
    if doc.doc_type in ["invoice", "resume", "form", "report"]:
        extract_fields(document_id, doc.doc_type, db)

    # =========================================================
    # Save metrics
    # =========================================================
    metrics.ocr_time_seconds = time.time() - pipeline_start
    doc.status = "ready"
    doc.processed_at = datetime.utcnow()
    db.add(metrics)
    db.commit()

    print(f"[OK] Document {document_id} processed: {doc.doc_type} ({metrics.total_chunks} chunks)")
