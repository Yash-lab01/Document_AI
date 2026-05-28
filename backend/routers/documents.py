"""
Document management routes — upload, list, delete, details.
"""
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.config import UPLOAD_DIR, MAX_FILE_SIZE_MB
from backend.models.database import get_db, Document, ProcessingMetric
from backend.models.schemas import DocumentResponse, DocumentListResponse
from backend.services.pipeline import process_document_pipeline

router = APIRouter()


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload a PDF document and trigger the processing pipeline."""
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Read file content
    content = await file.read()
    file_size = len(content)

    # Validate file size
    if file_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds {MAX_FILE_SIZE_MB}MB limit."
        )

    # Save file to uploads directory
    timestamp = int(time.time())
    safe_filename = f"{timestamp}_{file.filename}"
    file_path = UPLOAD_DIR / safe_filename

    with open(file_path, "wb") as f:
        f.write(content)

    # Create database record
    doc = Document(
        filename=file.filename,
        file_path=str(file_path),
        file_size_bytes=file_size,
        status="uploaded"
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # Trigger processing pipeline (synchronous for single-user)
    try:
        doc.status = "processing"
        db.commit()
        process_document_pipeline(doc.id, str(file_path), db)
        doc.status = "ready"
        doc.processed_at = datetime.utcnow()
        db.commit()
        db.refresh(doc)
    except Exception as e:
        doc.status = "failed"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    return doc


@router.get("/", response_model=DocumentListResponse)
def list_documents(db: Session = Depends(get_db)):
    """List all uploaded documents."""
    docs = db.query(Document).order_by(Document.upload_time.desc()).all()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(doc_id: int, db: Session = Depends(get_db)):
    """Get details for a specific document."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.delete("/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    """Delete a document and all associated data."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Delete file from disk
    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)

    # Delete extracted images
    from backend.models.database import ExtractedImage
    images = db.query(ExtractedImage).filter(ExtractedImage.document_id == doc_id).all()
    for img in images:
        if os.path.exists(img.image_path):
            os.remove(img.image_path)

    # Delete from ChromaDB
    try:
        from backend.services.embedding_service import delete_document_embeddings
        delete_document_embeddings(doc_id)
    except Exception:
        pass  # ChromaDB cleanup is best-effort

    # Cascade delete from MySQL (relationships handle this)
    db.delete(doc)
    db.commit()

    return {"detail": f"Document {doc_id} deleted successfully."}


@router.get("/{doc_id}/summary")
def get_summary(doc_id: int, db: Session = Depends(get_db)):
    """Generate or retrieve a document summary."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if doc.status != "ready":
        raise HTTPException(status_code=400, detail="Document is not yet processed.")

    from backend.services.llm_service import generate_summary
    summary = generate_summary(doc_id, db)
    return {"document_id": doc_id, "summary": summary}


@router.get("/{doc_id}/fields")
def get_fields(doc_id: int, db: Session = Depends(get_db)):
    """Get extracted fields for a document."""
    from backend.models.database import ExtractedField
    fields = db.query(ExtractedField).filter(ExtractedField.document_id == doc_id).all()
    return {"document_id": doc_id, "fields": fields}


@router.get("/{doc_id}/tables")
def get_tables(doc_id: int, db: Session = Depends(get_db)):
    """Get extracted tables for a document."""
    from backend.models.database import ExtractedTable
    tables = db.query(ExtractedTable).filter(ExtractedTable.document_id == doc_id).all()
    return {"document_id": doc_id, "tables": tables}


@router.get("/{doc_id}/images")
def get_images(doc_id: int, db: Session = Depends(get_db)):
    """Get extracted images for a document."""
    from backend.models.database import ExtractedImage
    images = db.query(ExtractedImage).filter(ExtractedImage.document_id == doc_id).all()
    return {"document_id": doc_id, "images": images}


@router.get("/{doc_id}/layout/{page_number}")
def get_page_layout(doc_id: int, page_number: int, db: Session = Depends(get_db)):
    """Get layout analysis results for a specific page."""
    from backend.models.database import PageLayout
    layouts = db.query(PageLayout).filter(
        PageLayout.document_id == doc_id,
        PageLayout.page_number == page_number
    ).all()
    return {"document_id": doc_id, "page_number": page_number, "regions": layouts}
