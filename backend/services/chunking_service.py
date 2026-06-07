"""
Text Chunking Service — Splits extracted text into chunks for RAG.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, page_number: int = None, region_type: str = "text_block") -> list[dict]:
    """
    Split text into overlapping chunks for embedding.
    Returns list of dicts with chunk_text, page_number, region_type.
    """
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_text(text)

    return [
        {
            "chunk_text": chunk,
            "page_number": page_number,
            "region_type": region_type,
            "chunk_index": idx
        }
        for idx, chunk in enumerate(chunks)
    ]


def chunk_document_pages(pages: list[dict]) -> list[dict]:
    """
    Chunk all pages of a document.
    pages: list of {"page_number": int, "text": str}
    """
    all_chunks = []
    global_index = 0

    for page in pages:
        if not page.get("text"):
            continue
        page_chunks = chunk_text(
            text=page["text"],
            page_number=page.get("page_number"),
            region_type=page.get("region_type", "text_block")
        )
        for chunk in page_chunks:
            chunk["chunk_index"] = global_index
            global_index += 1
            all_chunks.append(chunk)

    return all_chunks
