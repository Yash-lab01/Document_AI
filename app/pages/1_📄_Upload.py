"""
Upload Page — PDF upload with live classification and processing status.
"""
import streamlit as st
import httpx
import time

st.set_page_config(page_title="Upload Document", page_icon="📄", layout="wide")

BACKEND_URL = "http://localhost:8000"

st.markdown("## 📄 Upload Document")
st.markdown("Upload a PDF file to process it through the AI pipeline.")

# === File Upload ===
uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help="Maximum file size: 50MB"
)

if uploaded_file is not None:
    # Display file info
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Filename:** {uploaded_file.name}")
        st.markdown(f"**Size:** {uploaded_file.size / 1024:.1f} KB")
    with col2:
        st.markdown(f"**Type:** PDF Document")

    # Upload button
    if st.button("🚀 Process Document", type="primary", use_container_width=True):
        with st.status("Processing document...", expanded=True) as status:
            st.write("📤 Uploading file to backend...")

            try:
                # Upload to FastAPI
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = httpx.post(
                    f"{BACKEND_URL}/api/documents/upload",
                    files=files,
                    timeout=300  # 5 min timeout for processing
                )

                if response.status_code == 200:
                    doc = response.json()

                    st.write("🧠 TF Classification complete!")
                    st.write("🔍 Layout analysis complete!")
                    st.write("📝 OCR extraction complete!")
                    st.write("🔗 Embeddings generated!")

                    status.update(label="✅ Processing complete!", state="complete", expanded=True)

                    # Show results
                    st.success(f"Document processed successfully!")

                    # Classification result
                    st.markdown("### 🏷️ Classification Result")
                    result_col1, result_col2 = st.columns(2)
                    with result_col1:
                        doc_type = doc.get("doc_type", "unknown")
                        st.metric("Document Type", doc_type.replace("_", " ").title())
                    with result_col2:
                        confidence = doc.get("doc_type_confidence", 0)
                        st.metric("Confidence", f"{confidence * 100:.1f}%")

                    # Document info
                    st.markdown("### 📋 Document Info")
                    info_col1, info_col2, info_col3 = st.columns(3)
                    with info_col1:
                        st.metric("Pages", doc.get("page_count", "N/A"))
                    with info_col2:
                        size_mb = (doc.get("file_size_bytes", 0) or 0) / (1024 * 1024)
                        st.metric("File Size", f"{size_mb:.2f} MB")
                    with info_col3:
                        st.metric("Status", doc.get("status", "unknown").title())

                    # Quick actions
                    st.markdown("### ⚡ Quick Actions")
                    act_col1, act_col2, act_col3 = st.columns(3)
                    with act_col1:
                        st.page_link("pages/2_💬_Chat.py", label="💬 Chat with Document", use_container_width=True)
                    with act_col2:
                        st.page_link("pages/3_📊_Summary.py", label="📊 Get Summary", use_container_width=True)
                    with act_col3:
                        st.page_link("pages/4_🔍_Extract.py", label="🔍 View Extractions", use_container_width=True)

                else:
                    status.update(label="❌ Processing failed", state="error")
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")

            except httpx.ConnectError:
                status.update(label="❌ Connection failed", state="error")
                st.error("Cannot connect to backend. Make sure the FastAPI server is running:")
                st.code("uvicorn backend.main:app --reload --port 8000")

            except Exception as e:
                status.update(label="❌ Error", state="error")
                st.error(f"An error occurred: {str(e)}")
