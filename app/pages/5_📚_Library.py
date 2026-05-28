"""
Library Page — Browse and manage all uploaded documents.
"""
import streamlit as st
import httpx
from datetime import datetime

st.set_page_config(page_title="Document Library", page_icon="📚", layout="wide")

BACKEND_URL = "http://localhost:8000"

st.markdown("## 📚 Document Library")

# === Fetch Documents ===
try:
    response = httpx.get(f"{BACKEND_URL}/api/documents/", timeout=5)
    if response.status_code != 200:
        st.error("Failed to fetch documents.")
        st.stop()
    
    data = response.json()
    docs = data.get("documents", [])
    total = data.get("total", 0)

except httpx.ConnectError:
    st.error("Backend not running. Start with: `uvicorn backend.main:app --reload --port 8000`")
    st.stop()

if not docs:
    st.info("No documents uploaded yet. Go to the Upload page to add your first document.")
    st.stop()

st.markdown(f"**{total} document{'s' if total != 1 else ''}** in your library")

# === Document Cards ===
for doc in docs:
    status = doc.get("status", "unknown")
    status_emoji = {"ready": "✅", "processing": "⏳", "failed": "❌", "uploaded": "📤"}.get(status, "❓")
    doc_type = (doc.get("doc_type") or "unclassified").replace("_", " ").title()
    confidence = doc.get("doc_type_confidence", 0) or 0
    size_kb = (doc.get("file_size_bytes", 0) or 0) / 1024

    with st.container(border=True):
        col1, col2, col3, col4 = st.columns([3, 2, 2, 1])

        with col1:
            st.markdown(f"### 📄 {doc['filename']}")
            st.caption(f"ID: {doc['id']} • Uploaded: {doc.get('upload_time', 'N/A')}")

        with col2:
            st.markdown(f"**Type:** {doc_type}")
            st.markdown(f"**Confidence:** {confidence * 100:.1f}%")

        with col3:
            st.markdown(f"**Status:** {status_emoji} {status.title()}")
            st.markdown(f"**Pages:** {doc.get('page_count', 'N/A')} • {size_kb:.1f} KB")

        with col4:
            if st.button("🗑️", key=f"delete_{doc['id']}", help="Delete document"):
                try:
                    del_resp = httpx.delete(f"{BACKEND_URL}/api/documents/{doc['id']}", timeout=10)
                    if del_resp.status_code == 200:
                        st.success("Deleted!")
                        st.rerun()
                    else:
                        st.error("Delete failed.")
                except Exception:
                    st.error("Error deleting document.")
