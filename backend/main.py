"""
FastAPI backend entry point for Document AI System.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.models.database import init_db
from backend.routers import documents, chat

app = FastAPI(
    title="Document AI System",
    description="Multi-Modal Document AI with TensorFlow + LLM",
    version="1.0.0"
)

# CORS for Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])
app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])


@app.on_event("startup")
def on_startup():
    """Initialize database tables on startup."""
    init_db()


@app.get("/")
def root():
    return {"status": "running", "service": "Document AI Backend"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}
