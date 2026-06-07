"""
Application configuration loaded from environment variables.
"""
import os
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv

load_dotenv()

# === Project Root ===
PROJECT_ROOT = Path(__file__).parent.parent

# === MySQL ===
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "document_ai")
DATABASE_URL = f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"

# === Ollama ===
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm")

# === ChromaDB ===
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "chroma_db"))

# === File Storage ===
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(PROJECT_ROOT / "uploads")))
EXTRACTED_DIR = Path(os.getenv("EXTRACTED_DIR", str(PROJECT_ROOT / "extracted")))

# === TensorFlow Model Paths ===
CLASSIFIER_MODEL_PATH = os.getenv("CLASSIFIER_MODEL_PATH", str(PROJECT_ROOT / "ml" / "classifier" / "saved_model"))
LAYOUT_MODEL_PATH = os.getenv("LAYOUT_MODEL_PATH", str(PROJECT_ROOT / "ml" / "layout_analyzer" / "saved_model"))
ENHANCER_MODEL_PATH = os.getenv("ENHANCER_MODEL_PATH", str(PROJECT_ROOT / "ml" / "enhancer" / "saved_model"))

# === Processing Settings ===
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# === Ensure directories exist ===
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
