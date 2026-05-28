"""
Dataset download helper for TF model training.
"""
import os
from pathlib import Path

DATA_DIR = Path(__file__).parent / "raw"

DATASETS = {
    "rvl_cdip": {
        "name": "RVL-CDIP (Document Classification)",
        "url": "https://huggingface.co/datasets/rvl_cdip",
        "description": "400K document images across 16 classes. Use a subset for our 8 classes.",
        "usage": "Train the document classifier (ml/classifier/)"
    },
    "publaynet": {
        "name": "PubLayNet (Layout Detection)",
        "url": "https://github.com/ibm-aur-nlp/PubLayNet",
        "description": "360K document page annotations with text, table, figure, list, title regions.",
        "usage": "Train the layout analyzer (ml/layout_analyzer/) — use on Colab"
    },
    "synthetic": {
        "name": "Synthetic Degraded Documents",
        "description": "Generated from clean PDFs using ml/enhancer/train_enhancer.py --generate",
        "usage": "Train the quality enhancer (ml/enhancer/)"
    }
}


def print_dataset_info():
    """Print information about required datasets."""
    print("\n" + "=" * 60)
    print("  Document AI — Training Datasets")
    print("=" * 60)

    for key, info in DATASETS.items():
        print(f"\n📦 {info['name']}")
        print(f"   {info['description']}")
        if "url" in info:
            print(f"   URL: {info['url']}")
        print(f"   Usage: {info['usage']}")

    print("\n" + "=" * 60)
    print("  Quick Start:")
    print("  1. Download RVL-CDIP subset from HuggingFace")
    print("  2. Organize into class folders under ml/data/raw/classifier/")
    print("  3. Run: python ml/classifier/train_classifier.py --data_dir ml/data/raw/classifier")
    print("=" * 60 + "\n")


def setup_directory_structure():
    """Create the expected directory structure for training data."""
    dirs = [
        DATA_DIR / "classifier" / cls
        for cls in ["invoice", "research_paper", "resume", "legal_contract",
                     "report", "form", "letter", "other"]
    ]
    dirs += [
        DATA_DIR / "enhancer" / "clean",
        DATA_DIR / "enhancer" / "degraded",
        DATA_DIR / "layout",
    ]

    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    print("✅ Directory structure created under ml/data/raw/")
    print("   Place training images in the appropriate folders.")


if __name__ == "__main__":
    print_dataset_info()
    setup_directory_structure()
