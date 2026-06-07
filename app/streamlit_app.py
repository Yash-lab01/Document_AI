"""
Document AI System — Streamlit Main App
Multi-Modal Document Intelligence with TensorFlow + LLM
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
    /* Main theme background */
    .stApp {
        background-color: #0E1117;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 3rem;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.2rem;
        font-weight: 300;
    }
    
    /* Call to Action Container */
    .cta-container {
        text-align: center;
        margin: 2rem 0;
        padding: 1.5rem;
        background: rgba(102, 126, 234, 0.05);
        border: 1px dashed rgba(102, 126, 234, 0.3);
        border-radius: 12px;
    }
    
    /* Feature step cards */
    .step-card {
        background: linear-gradient(145deg, #1a1f36, #15192b);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        height: 250px; /* Force uniform height for symmetry */
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .step-card:hover {
        transform: translateY(-5px);
        border-color: rgba(102, 126, 234, 0.6);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.15);
    }
    .step-number {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #4fd1c5;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .step-card h3 {
        color: #667eea;
        font-size: 1.3rem;
        margin-top: 0;
        margin-bottom: 0.75rem;
    }
    .step-card p {
        color: #a0aec0;
        font-size: 0.9rem;
        line-height: 1.5;
        margin: 0;
    }

    /* Stat boxes */
    .stat-box {
        background: linear-gradient(145deg, #1a1f36, #15192b);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid rgba(102, 126, 234, 0.15);
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    }
    .stat-box .number {
        font-size: 2.5rem;
        font-weight: bold;
        color: #667eea;
        margin-bottom: 0.25rem;
    }
    .stat-box .label {
        color: #a0aec0;
        font-size: 0.9rem;
        font-weight: 500;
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

# === Main Header ===
st.markdown("""
<div class="main-header">
    <h1>🧠 Multi-Modal Document AI System</h1>
    <p>Intelligent, layout-aware PDF understanding powered by custom TensorFlow models & Local LLM RAG</p>
</div>
""", unsafe_allow_html=True)

# === Direct Call to Action (Upload Button) ===
st.markdown("""
<div class="cta-container">
    <h3 style="color: white; margin-bottom: 0.5rem;">Ready to process a new document?</h3>
    <p style="color: #a0aec0; margin-bottom: 1rem; font-size: 0.95rem;">
        Upload your document first to run classifier, quality enhancer, layout analysis, and build semantic index.
    </p>
</div>
""", unsafe_allow_html=True)

# Streamlit page link styled container
st.page_link(
    "pages/1_📄_Upload.py", 
    label="📤 Get Started: Upload & Process Document", 
    use_container_width=True,
    icon="🚀"
)

st.markdown("<br><h3 style='color: white;'>🗺️ Document Intelligence Pipeline Steps</h3>", unsafe_allow_html=True)
st.markdown("<p style='color: #a0aec0; font-size: 0.95rem;'>Follow these steps to analyze, summarize, and chat with your documents:</p>", unsafe_allow_html=True)

# === Feature Overview / Instruction Steps ===
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">Step 1</div>
        <h3>📄 Upload & Classify</h3>
        <p>Go to the <b>Upload</b> page to import your PDF. A MobileNetV2 classifier model immediately predicts the document type (invoice, resume, report, form, etc.) to customize downstream processing.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">Step 2</div>
        <h3>✨ Quality Enhancement</h3>
        <p>The system automatically checks scanned document pages for blurriness and noise. If a page has poor quality, a custom U-Net autoencoder model restores and sharpens the image before OCR.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">Step 3</div>
        <h3>🖼️ Layout Analysis</h3>
        <p>An EfficientNetB0 multi-label layout analyzer categorizes document content into structural zones: titles, paragraphs, tables, figures, and lists, preserving original visual context.</p>
    </div>
    """, unsafe_allow_html=True)

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">Step 4</div>
        <h3>📝 Smart Text Extraction</h3>
        <p>Native text is extracted directly from high-quality PDFs. Scanned pages are processed using localized OCR. Text is then logically chunked and stored as semantic vector embeddings.</p>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">Step 5</div>
        <h3>💬 RAG-Powered Chat</h3>
        <p>Once processed, open the <b>Chat</b> page. Ask any question. The local LLM uses vector search database (ChromaDB) to retrieve exact paragraphs and answer with page-level citations.</p>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">Step 6</div>
        <h3>📊 Summarize & Extract</h3>
        <p>Get a comprehensive summary of long documents in seconds using a smart sampled LLM query, or view automatically extracted key-value fields such as due dates, totals, names, and skills.</p>
    </div>
    """, unsafe_allow_html=True)

# === Quick Stats ===
st.markdown("---")
st.markdown("### 📈 System Status & Statistics")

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
            st.markdown(f'<div class="stat-box"><div class="number">{total_docs}</div><div class="label">Documents Processed</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-box"><div class="number">{ready_docs}</div><div class="label">Ready for Analysis</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="stat-box"><div class="number">{total_pages}</div><div class="label">Total Indexed Pages</div></div>', unsafe_allow_html=True)
        with c4:
            doc_types = set(d.get("doc_type", "other") for d in docs if d.get("doc_type"))
            # Filter out empty or none values
            doc_types = [t for t in doc_types if t and t != "none"]
            st.markdown(f'<div class="stat-box"><div class="number">{len(doc_types)}</div><div class="label">Unique Doc Types</div></div>', unsafe_allow_html=True)
    else:
        st.info("💡 Backend server is running. Start uploading files to populate statistics.")
except Exception:
    st.info("💡 Backend server connection offline. To run backend: `uvicorn backend.main:app --reload`")
