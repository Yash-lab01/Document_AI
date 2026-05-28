"""
Pydantic schemas for API request/response validation.
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel


# ============================================================
# Document Schemas
# ============================================================

class DocumentBase(BaseModel):
    filename: str

class DocumentResponse(DocumentBase):
    id: int
    file_path: str
    file_size_bytes: Optional[int] = None
    page_count: Optional[int] = None
    doc_type: Optional[str] = None
    doc_type_confidence: Optional[float] = None
    status: str
    upload_time: datetime
    processed_at: Optional[datetime] = None

    class Config:
        from_attributes = True

class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


# ============================================================
# Layout Schemas
# ============================================================

class PageLayoutResponse(BaseModel):
    id: int
    page_number: int
    region_type: str
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    confidence: float

    class Config:
        from_attributes = True


# ============================================================
# Chat Schemas
# ============================================================

class ChatQueryRequest(BaseModel):
    document_id: int
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[dict] = []

class ChatHistoryItem(BaseModel):
    id: int
    role: str
    message: str
    created_at: datetime

    class Config:
        from_attributes = True


# ============================================================
# Extraction Schemas
# ============================================================

class ExtractedFieldResponse(BaseModel):
    id: int
    field_name: str
    field_value: Optional[str] = None
    confidence: Optional[float] = None
    page_number: Optional[int] = None

    class Config:
        from_attributes = True

class ExtractedImageResponse(BaseModel):
    id: int
    image_path: str
    page_number: Optional[int] = None
    caption: Optional[str] = None

    class Config:
        from_attributes = True

class ExtractedTableResponse(BaseModel):
    id: int
    page_number: Optional[int] = None
    table_data: Optional[dict] = None
    csv_path: Optional[str] = None

    class Config:
        from_attributes = True


# ============================================================
# Summary Schema
# ============================================================

class SummaryResponse(BaseModel):
    document_id: int
    summary: str


# ============================================================
# Metrics Schema
# ============================================================

class ProcessingMetricResponse(BaseModel):
    id: int
    document_id: int
    ocr_time_seconds: Optional[float] = None
    classification_time_ms: Optional[float] = None
    layout_analysis_time_ms: Optional[float] = None
    enhancement_applied: bool = False
    ocr_confidence_avg: Optional[float] = None
    total_chunks: Optional[int] = None
    created_at: datetime

    class Config:
        from_attributes = True
