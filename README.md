# 🧠 Multi-Modal Document AI System

An AI-powered document intelligence platform that combines **TensorFlow computer vision models** with **LLM-based conversational AI** to understand, analyze, and interact with documents.

## ✨ Key Features

- **📄 Smart Upload & Classification** — TensorFlow CNN auto-classifies documents (invoice, research paper, resume, report, etc.)
- **🔍 Layout Analysis** — TF object detection identifies text blocks, tables, figures, and headers on each page
- **✨ Quality Enhancement** — U-Net autoencoder cleans scanned documents before OCR
- **💬 RAG-Powered Chat** — Ask natural language questions with cited sources
- **📊 Summarization** — LLM-generated document summaries
- **🏷️ Field Extraction** — Automatic extraction of structured data from invoices, resumes, forms
- **📈 Analytics Dashboard** — Processing metrics and model confidence visualization

## 🏗️ Architecture

```
PDF Upload → TF Classifier → TF Layout Analyzer → TF Enhancer (if needed)
    → OCR → Chunking → Embeddings → ChromaDB
    → RAG Query → LLM (Ollama) → Streamlit Chat UI
```

**TensorFlow handles all computer vision. LLM handles all NLP.**

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI + LangChain |
| CV Models | TensorFlow / Keras |
| Database | MySQL 8.0 |
| Vector DB | ChromaDB |
| LLM | Ollama (Llama 3 8B) |
| OCR | PaddleOCR + Tesseract |
| Embeddings | sentence-transformers |

## 🧠 TensorFlow Models

### 1. Document Classifier (MobileNetV2)
- Transfer learning on ImageNet weights
- 8 document classes
- ~70K trainable parameters (frozen base)
- Training: `python ml/classifier/train_classifier.py --data_dir ml/data/raw/classifier`

### 2. Layout Analyzer (ResNet50 / EfficientDet)
- Detects text, tables, figures, headers per page
- Trained on PubLayNet dataset
- Best trained on Google Colab (GPU recommended)

### 3. Quality Enhancer (U-Net Autoencoder)
- Cleans noisy/blurred scanned documents
- ~2M parameters, 23 layers
- Trained on synthetically degraded document pairs
- Training: `python ml/enhancer/train_enhancer.py --data_dir ml/data/raw/enhancer`

## 📦 Setup

### Prerequisites
- Python 3.10+
- MySQL 8.0
- Ollama

### Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/Document_AI.git
cd Document_AI

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Setup MySQL database
mysql -u root -p -e "CREATE DATABASE document_ai;"

# Pull LLM model
ollama pull llama3

# Configure environment
cp .env.example .env
# Edit .env with your MySQL credentials
```

### Running

```bash
# Terminal 1 — Start backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Start frontend
streamlit run app/streamlit_app.py
```

## 📁 Project Structure

```
Document_AI/
├── app/                          # Streamlit frontend
│   ├── streamlit_app.py          # Main app
│   └── pages/                    # Multi-page app
├── backend/                      # FastAPI backend
│   ├── main.py                   # API entry point
│   ├── models/                   # SQLAlchemy ORM + Pydantic
│   ├── routers/                  # API endpoints
│   └── services/                 # Business logic
│       ├── pipeline.py           # Main processing orchestrator
│       ├── tf_models.py          # TF model inference
│       ├── ocr_service.py        # OCR extraction
│       ├── embedding_service.py  # ChromaDB + embeddings
│       └── llm_service.py        # Ollama RAG pipeline
├── ml/                           # TensorFlow models
│   ├── classifier/               # Document classifier
│   ├── layout_analyzer/          # Layout detection
│   ├── enhancer/                 # Quality enhancement
│   └── data/                     # Training data
└── requirements.txt
```

## 📜 License

MIT
