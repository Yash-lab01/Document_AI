"""
SQLAlchemy ORM models and database connection for MySQL.
"""
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Text, Float,
    Boolean, Enum, BigInteger, ForeignKey, JSON, TIMESTAMP
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from backend.config import DATABASE_URL

# === Database Engine ===
engine = create_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_recycle=3600,
    echo=False
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Dependency for FastAPI — yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ============================================================
# ORM Models
# ============================================================

class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(500), nullable=False)
    file_path = Column(String(1000), nullable=False)
    file_size_bytes = Column(BigInteger)
    page_count = Column(Integer)
    doc_type = Column(String(100))              # TF classifier result
    doc_type_confidence = Column(Float)         # classifier confidence score
    status = Column(
        Enum("uploaded", "processing", "ready", "failed", name="doc_status"),
        default="uploaded"
    )
    upload_time = Column(TIMESTAMP, default=datetime.utcnow)
    processed_at = Column(TIMESTAMP, nullable=True)

    # Relationships
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    layouts = relationship("PageLayout", back_populates="document", cascade="all, delete-orphan")
    fields = relationship("ExtractedField", back_populates="document", cascade="all, delete-orphan")
    images = relationship("ExtractedImage", back_populates="document", cascade="all, delete-orphan")
    tables = relationship("ExtractedTable", back_populates="document", cascade="all, delete-orphan")
    chats = relationship("ChatHistory", back_populates="document", cascade="all, delete-orphan")
    metrics = relationship("ProcessingMetric", back_populates="document", cascade="all, delete-orphan")


class PageLayout(Base):
    """Stores TF layout analyzer results — bounding boxes per page."""
    __tablename__ = "page_layouts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    page_number = Column(Integer, nullable=False)
    region_type = Column(
        Enum("text_block", "table", "figure", "header", "footer", "equation", "caption", name="region_type")
    )
    bbox_x1 = Column(Float)
    bbox_y1 = Column(Float)
    bbox_x2 = Column(Float)
    bbox_y2 = Column(Float)
    confidence = Column(Float)

    document = relationship("Document", back_populates="layouts")


class DocumentChunk(Base):
    """Text chunks for RAG — linked to ChromaDB embeddings."""
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    chunk_text = Column(Text, nullable=False)
    page_number = Column(Integer)
    region_type = Column(String(50))
    chromadb_id = Column(String(255))
    created_at = Column(TIMESTAMP, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")


class ExtractedField(Base):
    """Structured fields extracted from invoices, forms, etc."""
    __tablename__ = "extracted_fields"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    field_name = Column(String(255), nullable=False)
    field_value = Column(Text)
    confidence = Column(Float)
    page_number = Column(Integer)

    document = relationship("Document", back_populates="fields")


class ExtractedImage(Base):
    """Images/figures extracted from documents."""
    __tablename__ = "extracted_images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    image_path = Column(String(1000), nullable=False)
    page_number = Column(Integer)
    caption = Column(Text)

    document = relationship("Document", back_populates="images")


class ExtractedTable(Base):
    """Tables extracted from documents."""
    __tablename__ = "extracted_tables"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    page_number = Column(Integer)
    table_data = Column(JSON)
    csv_path = Column(String(1000))

    document = relationship("Document", back_populates="tables")


class ChatHistory(Base):
    """Conversation history for document Q&A."""
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    role = Column(Enum("user", "assistant", name="chat_role"), nullable=False)
    message = Column(Text, nullable=False)
    created_at = Column(TIMESTAMP, default=datetime.utcnow)

    document = relationship("Document", back_populates="chats")


class ProcessingMetric(Base):
    """Performance metrics for document processing pipeline."""
    __tablename__ = "processing_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    ocr_time_seconds = Column(Float)
    classification_time_ms = Column(Float)
    layout_analysis_time_ms = Column(Float)
    enhancement_applied = Column(Boolean, default=False)
    ocr_confidence_avg = Column(Float)
    total_chunks = Column(Integer)
    created_at = Column(TIMESTAMP, default=datetime.utcnow)

    document = relationship("Document", back_populates="metrics")


def init_db():
    """Create all tables in MySQL."""
    Base.metadata.create_all(bind=engine)
    print("✅ Database tables created successfully.")


if __name__ == "__main__":
    init_db()
