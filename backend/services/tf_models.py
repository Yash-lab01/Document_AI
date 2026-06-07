"""
TensorFlow Model Service — Inference wrappers for the three TF models.
Loads saved models and provides prediction functions.
"""
import os
import numpy as np
from PIL import Image
from typing import Optional
from pathlib import Path

from backend.config import CLASSIFIER_MODEL_PATH, LAYOUT_MODEL_PATH, ENHANCER_MODEL_PATH

# === Lazy-loaded model instances ===
_classifier_model = None
_layout_model = None
_enhancer_model = None

# Document classes (must match training labels — 7 classes)
DOCUMENT_CLASSES = [
    "invoice", "research_paper", "resume",
    "form", "letter", "report", "other"
]


def _load_tf():
    """Lazy import TensorFlow to avoid slow startup when not needed."""
    import tensorflow as tf
    return tf


# ============================================================
# Model 1: Document Classifier
# ============================================================

def _find_model_file(model_dir):
    """Find a .keras or SavedModel in the given directory."""
    # Check for .keras file
    if os.path.isfile(model_dir) and model_dir.endswith('.keras'):
        return model_dir
    if os.path.isdir(model_dir):
        for f in os.listdir(model_dir):
            if f.endswith('.keras'):
                return os.path.join(model_dir, f)
        # Check for SavedModel format (saved_model.pb)
        if os.path.exists(os.path.join(model_dir, 'saved_model.pb')):
            return model_dir
    return None


def load_classifier():
    """Load the document classifier model."""
    global _classifier_model
    tf = _load_tf()
    if _classifier_model is None:
        model_path = _find_model_file(CLASSIFIER_MODEL_PATH)
        if model_path:
            _classifier_model = tf.keras.models.load_model(model_path)
            print("[OK] Document classifier loaded.")
        else:
            print("[WARN] Classifier model not found. Classification will be skipped.")
    return _classifier_model


def classify_document(page_image: Image.Image) -> tuple[str, float]:
    """
    Classify a document based on its first page image.
    Returns (class_name, confidence).
    """
    model = load_classifier()
    if model is None:
        return "other", 0.0

    tf = _load_tf()

    # Preprocess: resize to 224x224, normalize
    img = page_image.convert("RGB").resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model(img_array, training=False).numpy()
    class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][class_idx])

    doc_type = DOCUMENT_CLASSES[class_idx] if class_idx < len(DOCUMENT_CLASSES) else "other"
    return doc_type, confidence


# ============================================================
# Model 2: Layout Analyzer
# ============================================================

def load_layout_analyzer():
    """Load the layout analysis model (.keras format)."""
    global _layout_model
    tf = _load_tf()
    if _layout_model is None:
        model_path = _find_model_file(LAYOUT_MODEL_PATH)
        if model_path:
            _layout_model = tf.keras.models.load_model(model_path)
            print("[OK] Layout analyzer loaded.")
        else:
            print("[WARN] Layout model not found. Layout analysis will be skipped.")
    return _layout_model


# PubLayNet 5 classes (matches training)
LAYOUT_CLASSES = ["text_block", "title", "list", "table", "figure"]


def analyze_page_layout(page_image: Image.Image) -> list[dict]:
    """
    Multi-label layout classification — predicts which region types
    are present on a document page.
    Returns list of {region_type, bbox, confidence}.
    """
    model = load_layout_analyzer()
    if model is None:
        # Fallback: treat entire page as one text block
        return [{
            "region_type": "text_block",
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "confidence": 1.0
        }]

    # Preprocess — match training input size (640x640)
    img = page_image.convert("RGB").resize((640, 640))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict — sigmoid output (multi-label)
    predictions = model(img_array, training=False).numpy()[0]

    # Collect detected region types (threshold > 0.5)
    regions = []
    for i, score in enumerate(predictions):
        if score > 0.5 and i < len(LAYOUT_CLASSES):
            regions.append({
                "region_type": LAYOUT_CLASSES[i],
                "bbox": [0.0, 0.0, 1.0, 1.0],  # full page (multi-label, no bboxes)
                "confidence": float(score)
            })

    # Fallback if nothing detected
    return regions if regions else [{
        "region_type": "text_block",
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "confidence": 1.0
    }]


# ============================================================
# Model 3: Document Quality Enhancer
# ============================================================

def load_enhancer():
    """Load the quality enhancement model."""
    global _enhancer_model
    tf = _load_tf()
    if _enhancer_model is None:
        model_path = _find_model_file(ENHANCER_MODEL_PATH)
        if model_path:
            _enhancer_model = tf.keras.models.load_model(model_path)
            print("[OK] Quality enhancer loaded.")
        else:
            print("[WARN] Enhancer model not found. Enhancement will be skipped.")
    return _enhancer_model


def assess_quality(page_image: Image.Image) -> float:
    """
    Assess document page quality (0-1, lower = worse quality).
    Uses simple heuristics: blur detection, contrast check.
    """
    import cv2
    img_array = np.array(page_image.convert("L"))  # Grayscale

    # Laplacian variance (blur detection)
    laplacian_var = cv2.Laplacian(img_array, cv2.CV_64F).var()

    # Normalize to 0-1 (empirical thresholds)
    quality = min(laplacian_var / 500.0, 1.0)
    return quality


def enhance_page(page_image: Image.Image) -> Image.Image:
    """
    Enhance a poor-quality document page using the U-Net model.
    Falls back to OpenCV enhancement if model not available.
    """
    model = load_enhancer()

    if model is None:
        return _opencv_enhance(page_image)

    # Preprocess for U-Net (256x256 grayscale)
    original_size = page_image.size
    img = page_image.convert("L").resize((256, 256))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(np.expand_dims(img_array, axis=-1), axis=0)

    # Predict
    enhanced = model(img_array, training=False).numpy()
    enhanced = (enhanced[0, :, :, 0] * 255).astype(np.uint8)

    # Resize back to original
    enhanced_img = Image.fromarray(enhanced).resize(original_size)
    return enhanced_img


def _opencv_enhance(page_image: Image.Image) -> Image.Image:
    """Fallback enhancement using OpenCV (no TF model needed)."""
    import cv2
    img = np.array(page_image.convert("L"))

    # Denoise
    denoised = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)

    # Adaptive thresholding for binarization
    enhanced = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    return Image.fromarray(enhanced)
