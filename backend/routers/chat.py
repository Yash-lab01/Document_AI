"""
Chat routes — RAG-based document Q&A.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.models.database import get_db, Document, ChatHistory
from backend.models.schemas import ChatQueryRequest, ChatResponse, ChatHistoryItem

router = APIRouter()


@router.post("/query", response_model=ChatResponse)
def chat_query(request: ChatQueryRequest, db: Session = Depends(get_db)):
    """Ask a question about a document using RAG."""
    # Validate document exists and is ready
    doc = db.query(Document).filter(Document.id == request.document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if doc.status != "ready":
        raise HTTPException(status_code=400, detail="Document is not yet processed.")

    # Save user message
    user_msg = ChatHistory(
        document_id=request.document_id,
        role="user",
        message=request.question
    )
    db.add(user_msg)
    db.commit()

    # Get chat history for context (last 5 turns)
    history = db.query(ChatHistory).filter(
        ChatHistory.document_id == request.document_id
    ).order_by(ChatHistory.created_at.desc()).limit(10).all()
    history.reverse()

    chat_context = [{"role": h.role, "message": h.message} for h in history[:-1]]  # Exclude current message

    # Run RAG pipeline
    from backend.services.llm_service import rag_query
    answer, sources = rag_query(
        document_id=request.document_id,
        question=request.question,
        chat_history=chat_context,
        db=db
    )

    # Save assistant response
    assistant_msg = ChatHistory(
        document_id=request.document_id,
        role="assistant",
        message=answer
    )
    db.add(assistant_msg)
    db.commit()

    return ChatResponse(answer=answer, sources=sources)


@router.get("/history/{doc_id}", response_model=list[ChatHistoryItem])
def get_chat_history(doc_id: int, db: Session = Depends(get_db)):
    """Get full chat history for a document."""
    history = db.query(ChatHistory).filter(
        ChatHistory.document_id == doc_id
    ).order_by(ChatHistory.created_at.asc()).all()
    return history


@router.delete("/history/{doc_id}")
def clear_chat_history(doc_id: int, db: Session = Depends(get_db)):
    """Clear chat history for a document."""
    db.query(ChatHistory).filter(ChatHistory.document_id == doc_id).delete()
    db.commit()
    return {"detail": f"Chat history cleared for document {doc_id}."}
