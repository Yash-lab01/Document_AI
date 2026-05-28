"""
Embedding Service — ChromaDB vector storage and retrieval.
Uses sentence-transformers for embedding generation.
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from backend.config import CHROMA_PERSIST_DIR

# === Singleton instances ===
_embed_model = None
_chroma_client = None


def get_embed_model() -> SentenceTransformer:
    """Lazy-load the sentence-transformer embedding model."""
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


def get_chroma_client() -> chromadb.ClientAPI:
    """Get or create the ChromaDB persistent client."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return _chroma_client


def get_collection(document_id: int):
    """Get or create a ChromaDB collection for a document."""
    client = get_chroma_client()
    collection_name = f"doc_{document_id}"
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )


def store_embeddings(document_id: int, chunks: list[dict]) -> list[str]:
    """
    Generate embeddings for chunks and store in ChromaDB.
    Returns list of chromadb_ids.
    """
    if not chunks:
        return []

    model = get_embed_model()
    collection = get_collection(document_id)

    texts = [c["chunk_text"] for c in chunks]
    embeddings = model.encode(texts).tolist()

    ids = [f"doc{document_id}_chunk{c['chunk_index']}" for c in chunks]
    metadatas = [
        {
            "document_id": document_id,
            "page_number": c.get("page_number") or 0,
            "chunk_index": c["chunk_index"],
            "region_type": c.get("region_type", "text_block")
        }
        for c in chunks
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return ids


def search_similar(document_id: int, query: str, top_k: int = 5) -> list[dict]:
    """
    Search for chunks similar to the query.
    Returns list of {text, page_number, score}.
    """
    model = get_embed_model()
    collection = get_collection(document_id)

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    matches = []
    if results["documents"] and results["documents"][0]:
        for i, doc_text in enumerate(results["documents"][0]):
            matches.append({
                "text": doc_text,
                "page_number": results["metadatas"][0][i].get("page_number", 0),
                "region_type": results["metadatas"][0][i].get("region_type", "text_block"),
                "score": 1 - results["distances"][0][i]  # Convert distance to similarity
            })

    return matches


def delete_document_embeddings(document_id: int):
    """Delete all embeddings for a document from ChromaDB."""
    try:
        client = get_chroma_client()
        collection_name = f"doc_{document_id}"
        client.delete_collection(collection_name)
    except Exception:
        pass
