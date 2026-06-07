"""
Upload Page — PDF upload with live classification and processing status.
"""
import streamlit as st
import httpx
import time

st.set_page_config(page_title="Upload Document", page_icon="📄", layout="wide")

# === Custom CSS ===
st.markdown("""
<style>
    /* Styling for action cards */
    .action-card {
        background: linear-gradient(145deg, #1a1f36, #15192b);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 0.75rem;
        height: 160px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: transform 0.2s, border-color 0.2s;
    }
    .action-card:hover {
        transform: translateY(-2px);
        border-color: rgba(102, 126, 234, 0.5);
    }
    .action-card h4 {
        color: #667eea;
        font-size: 1.15rem;
        margin-top: 0;
        margin-bottom: 0.5rem;
    }
    .action-card p {
        color: #a0aec0;
        font-size: 0.85rem;
        line-height: 1.4;
        margin: 0;
    }
    /* Style st.page_link specifically */
    div[data-testid="stPageLink"] a, div[data-testid="stPageLink"] button {
        background-color: #667eea !important;
        color: white !important;
        border-radius: 8px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: bold !important;
        text-align: center !important;
        text-decoration: none !important;
        display: block !important;
        transition: background-color 0.2s !important;
        border: none !important;
    }
    div[data-testid="stPageLink"] a:hover, div[data-testid="stPageLink"] button:hover {
        background-color: #764ba2 !important;
        color: white !important;
    }
    div[data-testid="stPageLink"] a p, div[data-testid="stPageLink"] button p {
        color: white !important;
        font-weight: bold !important;
        margin: 0 !important;
    }
    div[data-testid="stPageLink"] a * {
        color: white !important;
        font-weight: bold !important;
    }
    [data-testid="stPageLink"] p, [data-testid="stPageLink"] span, [data-testid="stPageLink"] a {
        color: white !important;
        font-weight: bold !important;
    }
    .stPageLink a, .stPageLink button, .stPageLink p, .stPageLink span, .stPageLink *,
    [data-testid="stPageLink"] a, [data-testid="stPageLink"] button, [data-testid="stPageLink"] p, [data-testid="stPageLink"] span, [data-testid="stPageLink"] * {
        color: white !important;
        font-weight: bold !important;
        text-decoration: none !important;
    }
</style>
""", unsafe_allow_html=True)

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
                    st.markdown("---")
                    st.markdown("### ⚡ Quick Actions")
                    act_col1, act_col2, act_col3 = st.columns(3)
                    with act_col1:
                        st.markdown("""
                        <div class="action-card">
                            <h4>💬 Chat with Document</h4>
                            <p>Ask natural language questions about details, facts, or figures, and retrieve source-cited answers.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.page_link("pages/2_💬_Chat.py", label="Open Chat 💬", use_container_width=True)
                    with act_col2:
                        st.markdown("""
                        <div class="action-card">
                            <h4>📊 Get Summary</h4>
                            <p>Generate a condensed, sampled summary containing key points and conclusions from the text.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.page_link("pages/3_📊_Summary.py", label="Open Summary 📊", use_container_width=True)
                    with act_col3:
                        st.markdown("""
                        <div class="action-card">
                            <h4>🔍 View Extractions</h4>
                            <p>Browse detected layouts (paragraphs, titles, lists, tables, figures) and structured key-value fields.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.page_link("pages/4_🔍_Extract.py", label="Open Extractions 🔍", use_container_width=True)

                else:
                    status.update(label="❌ Processing failed", state="error")
                    try:
                        error_detail = response.json().get('detail', 'Unknown error')
                    except Exception:
                        error_detail = response.text[:500]
                    st.error(f"Error ({response.status_code}): {error_detail}")

            except httpx.ConnectError:
                status.update(label="❌ Connection failed", state="error")
                st.error("Cannot connect to backend. Make sure the FastAPI server is running:")
                st.code("uvicorn backend.main:app --reload --port 8000")

            except Exception as e:
                status.update(label="❌ Error", state="error")
                st.error(f"An error occurred: {str(e)}")
