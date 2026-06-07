# 🧠 Multi-Modal Document AI System

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0080FF?style=flat)](https://github.com/chroma-core/chroma)
[![Ollama](https://img.shields.io/badge/Ollama-black?style=flat)](https://ollama.com/)

An advanced, layout-aware document intelligence platform that combines **TensorFlow deep learning computer vision models** with **Local LLM-based RAG (Retrieval-Augmented Generation)** to parse, classify, enhance, summarize, and query complex PDF documents.

---

## ✨ Key Features & Architecture Flow

The system runs a multi-stage, multi-modal ingestion pipeline on every uploaded PDF:

```
                  ┌──────────────────────┐
                  │   Uploaded PDF File  │
                  └──────────┬───────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │  1. MobileNetV2 Classify  │ ──► [Invoice, Resume, Report, Form, etc.]
               └─────────────┬─────────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │  2. EfficientNetB0 Layout │ ──► [Text, Title, List, Table, Figure]
               └─────────────┬─────────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │ 3. Quality Assess (Blur)  │
               └─────────────┬─────────────┘
                             ├──────────────────────────┐ (Blurry / Poor Contrast)
                             ▼ (Clear Page)             ▼
               ┌───────────────────────────┐      ┌───────────────┐
               │    4. Native Text Parse   │      │ 3a. U-Net Fit │ ──► [Enhanced Image]
               └─────────────┬─────────────┘      └───────┬───────┘
                             │                            │
                             ▼                            ▼
               ┌───────────────────────────┐      ┌───────────────┐
               │ 5. Store SQLite/MySQL DB  │◄─────│  4a. OCR Run  │
               └─────────────┬─────────────┘      └───────────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │   6. LangChain Chunking   │
               └─────────────┬─────────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │  7. all-MiniLM-L6-v2 Embed│
               └─────────────┬─────────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │   8. ChromaDB Storage     │
               └─────────────┬─────────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │  9. RAG Query & Ollama   │
               └───────────────────────────┘
```

1. **📄 Document Classification**: Runs a custom MobileNetV2 CNN model on the first page to categorize documents into `invoice`, `research_paper`, `resume`, `form`, `letter`, `report`, or `other`.
2. **🖼️ Layout Analysis**: Runs an EfficientNetB0 multi-label classifier to predict page structure segments (`text_block`, `title`, `list`, `table`, `figure`).
3. **✨ Image Enhancement**: Checks page contrast and blur using Laplacian variance. Bad pages are restored using a custom U-Net autoencoder before processing.
4. **📝 Smart OCR Routing**: Extracts high-quality native vector text from digital PDFs or triggers a cached singleton instance of PaddleOCR/Tesseract on image-only scanned files.
5. **💬 Citations-Ready Chat**: Implements a RAG pipeline utilizing SentenceTransformers (`all-MiniLM-L6-v2`) and ChromaDB vector database. Retained text chunks map directly back to page numbers and layout regions.
6. **📊 Sampled Summarization**: Features map-reduce summarization with intelligent token-sampling (beginning, middle, end) to prevent LLM timeouts on large documents.
7. **🏷️ Metadata Field Extraction**: Automatically parses key-value pairs (like `invoice_number`, `vendor_name`, `email`, or `total_amount`) dynamically depending on document type.

---

## 🛠️ Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Frontend** | Streamlit | Responsive dashboard, chat interface, analytics visualizations |
| **Backend** | FastAPI | High-performance asynchronous REST API |
| **Models** | TensorFlow / Keras | MobileNetV2 (Classification), EfficientNetB0 (Layout), U-Net (Quality) |
| **Database** | MySQL | Metadata persistence (document schemas, regions, extracted fields) |
| **Vector DB** | ChromaDB | Local vector store with cosine similarity index |
| **LLM Orchestration** | LangChain / Ollama | Local LLM inference engine running `mistral` or `llama3` |
| **OCR Engine** | PaddleOCR + Tesseract | Image-based character extraction |

---

## 🧠 TensorFlow Models Details

### 1. Document Classifier (MobileNetV2)
- Input: `(224, 224, 3)`
- Outputs: Softmax probability across 7 document classes
- Script: `ml/classifier/train_classifier.py`

### 2. Layout Analyzer (EfficientNetB0)
- Input: `(640, 640, 3)`
- Outputs: Sigmoid multi-label output for layout structures (`text_block`, `title`, `list`, `table`, `figure`)
- Script: `ml/layout_analyzer/train_layout_analyzer.py`

### 3. Quality Enhancer (U-Net Autoencoder)
- Input: `(256, 256, 1)` (Grayscale)
- Outputs: De-noised, enhanced binarized page image
- Script: `ml/enhancer/train_enhancer.py`

---

## ⚡ Performance Optimizations

This codebase has been optimized for low-latency desktop execution:
*   **Direct Model Execution**: Pre-compiles TensorFlow computation graphs and calls models directly (`model(img_array, training=False).numpy()`) rather than invoking `model.predict()`, bypassing internal batching and setup overhead. **(30x faster single-image inference: ~0.05s vs 2.5s)**.
*   **PaddleOCR Cache**: Instantiates and loads the heavy PaddleOCR weights into memory once as a global singleton on startup instead of reloading them per-page.
*   **Sampled Summarization**: Reduces RAG LLM calls from 20+ sequential prompts to 1-2 key structural prompts, preventing HTTP timeouts on documents of 150+ pages.

---

## 📦 Setup & Installation

### Prerequisites
- Python 3.10 or 3.11
- MySQL 8.0 server running locally
- [Ollama](https://ollama.com/) (installed and running)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/yourusername/Document_AI.git
cd Document_AI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Linux/macOS
# OR
venv\Scripts\activate     # On Windows

# Install requirements
pip install -r requirements.txt
```

### 2. Configure Local Environment
Create a `.env` file in the root directory:
```ini
# Database configuration
DATABASE_URL=mysql+pymysql://root:Yash%402003@localhost:3306/document_ai

# Ollama local LLM settings
OLLAMA_API_BASE=http://localhost:11434
OLLAMA_MODEL=mistral   # Or openhermes, dolphin-mistral, llama3

# Models location
CLASSIFIER_MODEL_PATH=saved_model/classifier
LAYOUT_MODEL_PATH=saved_model/layout_analyzer
ENHANCER_MODEL_PATH=saved_model/quality_enhancer
```

### 3. Initialize MySQL Database
Make sure MySQL is running, then create the database structure:
```bash
python -c "from backend.models.database import init_db; init_db()"
```

### 4. Pull local LLM
```bash
ollama pull mistral
```

---

## 🚀 Execution

Start the application components in separate terminal windows:

### Terminal 1: Backend API
```bash
# Activate virtual environment
venv\Scripts\activate
# Start FastAPI backend
python -m uvicorn backend.main:app --port 8000 --reload
```

### Terminal 2: Streamlit Dashboard
```bash
# Activate virtual environment
venv\Scripts\activate
# Start Streamlit
python -m streamlit run app/streamlit_app.py --server.port 8501
```

Open `http://localhost:8501` to use the interactive interface!

---

## 📜 License
This project is licensed under the MIT License.
