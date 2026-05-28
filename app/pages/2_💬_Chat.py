"""
Chat Page — RAG-powered document Q&A with conversation history.
"""
import streamlit as st
import httpx

st.set_page_config(page_title="Chat with Document", page_icon="💬", layout="wide")

BACKEND_URL = "http://localhost:8000"

st.markdown("## 💬 Chat with Document")

# === Document Selection ===
try:
    response = httpx.get(f"{BACKEND_URL}/api/documents/", timeout=5)
    if response.status_code == 200:
        docs = response.json().get("documents", [])
        ready_docs = [d for d in docs if d.get("status") == "ready"]

        if not ready_docs:
            st.info("No processed documents found. Upload a document first.")
            st.stop()

        # Document selector
        doc_options = {f"{d['filename']} (ID: {d['id']}, Type: {d.get('doc_type', 'N/A')})": d['id'] for d in ready_docs}
        selected = st.selectbox("Select a document to chat with:", options=list(doc_options.keys()))
        doc_id = doc_options[selected]

    else:
        st.error("Failed to fetch documents from backend.")
        st.stop()
except httpx.ConnectError:
    st.error("Backend not running. Start it with: `uvicorn backend.main:app --reload --port 8000`")
    st.stop()

# === Initialize Chat State ===
if "messages" not in st.session_state or st.session_state.get("current_doc_id") != doc_id:
    st.session_state.messages = []
    st.session_state.current_doc_id = doc_id

    # Load existing chat history
    try:
        hist_response = httpx.get(f"{BACKEND_URL}/api/chat/history/{doc_id}", timeout=5)
        if hist_response.status_code == 200:
            history = hist_response.json()
            for msg in history:
                st.session_state.messages.append({
                    "role": msg["role"],
                    "content": msg["message"]
                })
    except Exception:
        pass

# === Sidebar: Document Info ===
with st.sidebar:
    st.markdown("### 📄 Document Info")
    doc_info = next((d for d in ready_docs if d["id"] == doc_id), None)
    if doc_info:
        st.markdown(f"**File:** {doc_info['filename']}")
        st.markdown(f"**Type:** {(doc_info.get('doc_type') or 'N/A').replace('_', ' ').title()}")
        st.markdown(f"**Pages:** {doc_info.get('page_count', 'N/A')}")
        confidence = doc_info.get('doc_type_confidence', 0) or 0
        st.markdown(f"**Classification Confidence:** {confidence * 100:.1f}%")

    st.markdown("---")
    if st.button("🗑️ Clear Chat History"):
        try:
            httpx.delete(f"{BACKEND_URL}/api/chat/history/{doc_id}", timeout=5)
        except Exception:
            pass
        st.session_state.messages = []
        st.rerun()

# === Display Chat Messages ===
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# === Chat Input ===
if prompt := st.chat_input("Ask a question about this document..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Get AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = httpx.post(
                    f"{BACKEND_URL}/api/chat/query",
                    json={"document_id": doc_id, "question": prompt},
                    timeout=120
                )

                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "No response generated.")
                    sources = data.get("sources", [])

                    st.markdown(answer)

                    # Show sources
                    if sources:
                        with st.expander("📚 Sources"):
                            for i, src in enumerate(sources):
                                st.markdown(f"**Source {i+1}** — Page {src.get('page_number', '?')} "
                                           f"(Relevance: {src.get('relevance_score', 0):.1%})")
                                st.caption(src.get("text_preview", ""))
                                st.markdown("---")

                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    error_msg = response.json().get("detail", "Unknown error")
                    st.error(f"Error: {error_msg}")

            except httpx.ConnectError:
                st.error("Backend not reachable.")
            except Exception as e:
                st.error(f"Error: {str(e)}")
