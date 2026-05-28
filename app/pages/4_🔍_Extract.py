"""
Extract Page — View extracted fields, tables, and images.
"""
import streamlit as st
import httpx
import pandas as pd

st.set_page_config(page_title="Smart Extraction", page_icon="🔍", layout="wide")

BACKEND_URL = "http://localhost:8000"

st.markdown("## 🔍 Smart Extraction")

# === Document Selection ===
try:
    response = httpx.get(f"{BACKEND_URL}/api/documents/", timeout=5)
    if response.status_code == 200:
        docs = response.json().get("documents", [])
        ready_docs = [d for d in docs if d.get("status") == "ready"]

        if not ready_docs:
            st.info("No processed documents. Upload a document first.")
            st.stop()

        doc_options = {f"{d['filename']} (Type: {d.get('doc_type', 'N/A')})": d['id'] for d in ready_docs}
        selected = st.selectbox("Select a document:", options=list(doc_options.keys()))
        doc_id = doc_options[selected]

    else:
        st.error("Failed to fetch documents.")
        st.stop()
except httpx.ConnectError:
    st.error("Backend not running.")
    st.stop()

# === Tabs for different extraction types ===
tab_fields, tab_tables, tab_images, tab_layout = st.tabs([
    "📋 Extracted Fields", "📊 Tables", "🖼️ Images", "🗺️ Layout"
])

# === Extracted Fields ===
with tab_fields:
    try:
        resp = httpx.get(f"{BACKEND_URL}/api/documents/{doc_id}/fields", timeout=10)
        if resp.status_code == 200:
            fields = resp.json().get("fields", [])
            if fields:
                df = pd.DataFrame(fields)
                st.dataframe(df[["field_name", "field_value", "confidence"]], use_container_width=True)

                # Download as CSV
                csv = df.to_csv(index=False)
                st.download_button("📥 Download as CSV", csv, f"fields_doc_{doc_id}.csv", "text/csv")
            else:
                st.info("No fields extracted. Field extraction works best for invoices, resumes, and forms.")
    except Exception as e:
        st.error(f"Error loading fields: {e}")

# === Extracted Tables ===
with tab_tables:
    try:
        resp = httpx.get(f"{BACKEND_URL}/api/documents/{doc_id}/tables", timeout=10)
        if resp.status_code == 200:
            tables = resp.json().get("tables", [])
            if tables:
                for i, table in enumerate(tables):
                    st.markdown(f"**Table {i+1}** — Page {table.get('page_number', '?')}")
                    if table.get("table_data"):
                        st.dataframe(pd.DataFrame(table["table_data"]), use_container_width=True)
                    st.markdown("---")
            else:
                st.info("No tables detected in this document.")
    except Exception as e:
        st.error(f"Error loading tables: {e}")

# === Extracted Images ===
with tab_images:
    try:
        resp = httpx.get(f"{BACKEND_URL}/api/documents/{doc_id}/images", timeout=10)
        if resp.status_code == 200:
            images = resp.json().get("images", [])
            if images:
                cols = st.columns(3)
                for i, img in enumerate(images):
                    with cols[i % 3]:
                        try:
                            st.image(img["image_path"], caption=f"Page {img.get('page_number', '?')}")
                        except Exception:
                            st.markdown(f"📷 Image: {img['image_path']}")
            else:
                st.info("No images found in this document.")
    except Exception as e:
        st.error(f"Error loading images: {e}")

# === Layout Analysis ===
with tab_layout:
    doc_info = next((d for d in ready_docs if d["id"] == doc_id), None)
    page_count = doc_info.get("page_count", 1) if doc_info else 1

    page_num = st.number_input("Page number:", min_value=1, max_value=max(page_count or 1, 1), value=1)

    try:
        resp = httpx.get(f"{BACKEND_URL}/api/documents/{doc_id}/layout/{page_num}", timeout=10)
        if resp.status_code == 200:
            regions = resp.json().get("regions", [])
            if regions:
                st.markdown(f"**Found {len(regions)} regions on page {page_num}:**")
                for region in regions:
                    region_data = region if isinstance(region, dict) else {"region_type": str(region)}
                    r_type = region_data.get("region_type", "unknown")
                    confidence = region_data.get("confidence", 0)
                    icon = {"text_block": "📝", "table": "📊", "figure": "🖼️",
                            "header": "📌", "footer": "📎", "equation": "🔢",
                            "caption": "💬"}.get(r_type, "📄")
                    st.markdown(f"{icon} **{r_type.replace('_', ' ').title()}** — "
                               f"Confidence: {confidence:.1%}")
            else:
                st.info("No layout data for this page.")
    except Exception as e:
        st.error(f"Error loading layout: {e}")
