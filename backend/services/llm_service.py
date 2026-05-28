"""
LLM Service — Ollama integration for RAG Q&A and summarization.
"""
from langchain_ollama import OllamaLLM
from sqlalchemy.orm import Session

from backend.config import OLLAMA_BASE_URL, OLLAMA_MODEL, TOP_K_RESULTS
from backend.services.embedding_service import search_similar
from backend.models.database import DocumentChunk

# === LLM Instance ===
_llm = None


def get_llm() -> OllamaLLM:
    """Lazy-load the Ollama LLM."""
    global _llm
    if _llm is None:
        _llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )
    return _llm


def rag_query(document_id: int, question: str, chat_history: list[dict], db: Session) -> tuple[str, list[dict]]:
    """
    RAG pipeline: retrieve relevant chunks → augment prompt → generate answer.
    Returns (answer_text, sources_list).
    """
    llm = get_llm()

    # 1. Retrieve relevant chunks from ChromaDB
    relevant_chunks = search_similar(document_id, question, top_k=TOP_K_RESULTS)

    if not relevant_chunks:
        return "I couldn't find relevant information in this document to answer your question.", []

    # 2. Build context from retrieved chunks
    context_parts = []
    sources = []
    for i, chunk in enumerate(relevant_chunks):
        context_parts.append(f"[Source {i+1} - Page {chunk['page_number']}]\n{chunk['text']}")
        sources.append({
            "page_number": chunk["page_number"],
            "text_preview": chunk["text"][:200],
            "relevance_score": round(chunk["score"], 3)
        })

    context = "\n\n".join(context_parts)

    # 3. Build conversation history
    history_text = ""
    if chat_history:
        history_parts = []
        for msg in chat_history[-5:]:  # Last 5 messages
            role = "User" if msg["role"] == "user" else "Assistant"
            history_parts.append(f"{role}: {msg['message']}")
        history_text = "\n".join(history_parts)

    # 4. Build the prompt
    prompt = f"""You are a helpful document analysis assistant. Answer the user's question based ONLY on the provided document context. If the answer is not in the context, say so clearly.

{f"Previous conversation:{chr(10)}{history_text}{chr(10)}" if history_text else ""}
Document Context:
{context}

User Question: {question}

Instructions:
- Answer based ONLY on the provided context
- Cite the source numbers [Source X] when referencing information
- If the context doesn't contain enough information, say so
- Be concise and accurate

Answer:"""

    # 5. Generate response
    answer = llm.invoke(prompt)

    return answer.strip(), sources


def generate_summary(document_id: int, db: Session) -> str:
    """Generate a summary of the entire document using map-reduce approach."""
    llm = get_llm()

    # Get all chunks for the document
    chunks = db.query(DocumentChunk).filter(
        DocumentChunk.document_id == document_id
    ).order_by(DocumentChunk.chunk_index).all()

    if not chunks:
        return "No text content found in this document."

    # For short documents, summarize directly
    all_text = "\n".join([c.chunk_text for c in chunks])

    if len(all_text) < 3000:
        prompt = f"""Summarize the following document concisely. Include key points, main topics, and important details.

Document:
{all_text}

Summary:"""
        return llm.invoke(prompt).strip()

    # For longer documents, use map-reduce
    # Step 1: Summarize each chunk
    chunk_summaries = []
    for chunk in chunks[:20]:  # Limit to first 20 chunks to avoid context overflow
        prompt = f"""Summarize the following text section in 2-3 sentences:

{chunk.chunk_text}

Summary:"""
        summary = llm.invoke(prompt).strip()
        chunk_summaries.append(summary)

    # Step 2: Combine chunk summaries
    combined = "\n".join(chunk_summaries)
    final_prompt = f"""The following are summaries of different sections of a document. Create a comprehensive final summary that covers all key points.

Section Summaries:
{combined}

Final Summary:"""

    return llm.invoke(final_prompt).strip()
