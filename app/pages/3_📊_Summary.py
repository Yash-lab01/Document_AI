"""
Summary Page — Document summarization using LLM.
"""
import streamlit as st
import httpx

st.set_page_config(page_title="Document Summary", page_icon="📊", layout="wide")

BACKEND_URL = "http://localhost:8000"

st.markdown("## 📊 Document Summary")

# === Document Selection ===
try:
    response = httpx.get(f"{BACKEND_URL}/api/documents/", timeout=5)
    if response.status_code == 200:
        docs = response.json().get("documents", [])
        ready_docs = [d for d in docs if d.get("status") == "ready"]

        if not ready_docs:
            st.info("No processed documents found. Upload a document first.")
            st.stop()

        doc_options = {f"{d['filename']} (Type: {d.get('doc_type', 'N/A')})": d['id'] for d in ready_docs}
        selected = st.selectbox("Select a document:", options=list(doc_options.keys()))
        doc_id = doc_options[selected]

    else:
        st.error("Failed to fetch documents.")
        st.stop()
except httpx.ConnectError:
    st.error("Backend not running. Start with: `uvicorn backend.main:app --reload --port 8000`")
    st.stop()

# === Generate Summary ===
if st.button("📝 Generate Summary", type="primary", use_container_width=True):
    with st.spinner("Generating summary... This may take a moment for long documents."):
        try:
            response = httpx.get(
                f"{BACKEND_URL}/api/documents/{doc_id}/summary",
                timeout=600  # 10 min — large docs need time for LLM
            )

            if response.status_code == 200:
                data = response.json()
                summary = data.get("summary", "No summary generated.")

                st.markdown("### 📋 Summary")
                st.markdown(summary)

                # Download option
                st.download_button(
                    label="📥 Download Summary",
                    data=summary,
                    file_name=f"summary_doc_{doc_id}.txt",
                    mime="text/plain"
                )
            else:
                st.error(f"Error: {response.json().get('detail', 'Unknown error')}")

        except Exception as e:
            st.error(f"Error generating summary: {str(e)}")
