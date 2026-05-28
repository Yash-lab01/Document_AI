"""
Document AI System — Streamlit Main App
Multi-Modal Document AI with TensorFlow + LLM
"""
import streamlit as st

# === Page Config ===
st.set_page_config(
    page_title="Document AI System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# === Custom CSS ===
st.markdown("""
<style>
    /* Main theme */
    .stApp {
        background-color: #0E1117;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1.1rem;
    }
    
    /* Feature cards */
    .feature-card {
        background: linear-gradient(145deg, #1a1f36, #1e2440);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: transform 0.2s;
    }
    .feature-card:hover {
        transform: translateY(-2px);
        border-color: rgba(102, 126, 234, 0.5);
    }
    .feature-card h3 {
        color: #667eea;
        margin-bottom: 0.5rem;
    }
    .feature-card p {
        color: #a0aec0;
        font-size: 0.9rem;
    }

    /* Stat boxes */
    .stat-box {
        background: linear-gradient(145deg, #1a1f36, #1e2440);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid rgba(102, 126, 234, 0.15);
    }
    .stat-box .number {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea;
    }
    .stat-box .label {
        color: #a0aec0;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# === Main Header ===
st.markdown("""
<div class="main-header">
    <h1>🧠 Document AI System</h1>
    <p>Multi-Modal Document Intelligence powered by TensorFlow + LLM</p>
</div>
""", unsafe_allow_html=True)

# === Feature Overview ===
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3>📄 Upload & Classify</h3>
        <p>Upload PDFs and get instant AI-powered document classification using a custom TensorFlow CNN model.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3>💬 Chat with Documents</h3>
        <p>Ask natural language questions about your documents using RAG-powered conversational AI.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h3>🔍 Smart Extraction</h3>
        <p>Automatically extract fields, tables, and images with layout-aware TensorFlow analysis.</p>
    </div>
    """, unsafe_allow_html=True)

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""
    <div class="feature-card">
        <h3>📊 Summarization</h3>
        <p>Generate concise summaries of documents using LLM-powered map-reduce pipeline.</p>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""
    <div class="feature-card">
        <h3>🖼️ Layout Analysis</h3>
        <p>TensorFlow object detection identifies text blocks, tables, figures, headers on each page.</p>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div class="feature-card">
        <h3>✨ Quality Enhancement</h3>
        <p>U-Net autoencoder cleans up scanned documents before OCR for better accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

# === Quick Stats ===
st.markdown("---")
st.markdown("### 📈 System Overview")

try:
    import httpx
    response = httpx.get("http://localhost:8000/api/documents/", timeout=3)
    if response.status_code == 200:
        data = response.json()
        total_docs = data.get("total", 0)
        docs = data.get("documents", [])
        ready_docs = sum(1 for d in docs if d.get("status") == "ready")
        total_pages = sum(d.get("page_count", 0) or 0 for d in docs)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="stat-box"><div class="number">{total_docs}</div><div class="label">Documents Uploaded</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-box"><div class="number">{ready_docs}</div><div class="label">Documents Ready</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="stat-box"><div class="number">{total_pages}</div><div class="label">Total Pages</div></div>', unsafe_allow_html=True)
        with c4:
            doc_types = set(d.get("doc_type", "other") for d in docs if d.get("doc_type"))
            st.markdown(f'<div class="stat-box"><div class="number">{len(doc_types)}</div><div class="label">Document Types</div></div>', unsafe_allow_html=True)
    else:
        st.info("⚡ Start the backend server to see system stats: `uvicorn backend.main:app --reload`")
except Exception:
    st.info("⚡ Start the backend server to see system stats: `uvicorn backend.main:app --reload`")

# === Getting Started ===
st.markdown("---")
st.markdown("### 🚀 Getting Started")
st.markdown("""
1. **Start the backend**: `uvicorn backend.main:app --reload --port 8000`
2. **Navigate to Upload** page in the sidebar to upload a PDF
3. **Explore** the Chat, Summary, and Extract pages for document intelligence
""")
