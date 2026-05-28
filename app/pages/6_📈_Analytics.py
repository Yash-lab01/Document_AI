"""
Analytics Page — Processing metrics and model performance dashboard.
"""
import streamlit as st
import httpx
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(page_title="Analytics", page_icon="📈", layout="wide")

BACKEND_URL = "http://localhost:8000"

st.markdown("## 📈 Analytics Dashboard")

# === Fetch Documents ===
try:
    response = httpx.get(f"{BACKEND_URL}/api/documents/", timeout=5)
    if response.status_code != 200:
        st.error("Failed to fetch data.")
        st.stop()

    docs = response.json().get("documents", [])
    if not docs:
        st.info("No documents processed yet. Upload documents to see analytics.")
        st.stop()

except httpx.ConnectError:
    st.error("Backend not running.")
    st.stop()

df = pd.DataFrame(docs)

# === Overview Metrics ===
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Documents", len(df))
with col2:
    ready = len(df[df["status"] == "ready"]) if "status" in df.columns else 0
    st.metric("Processed", ready)
with col3:
    total_pages = df["page_count"].sum() if "page_count" in df.columns else 0
    st.metric("Total Pages", int(total_pages))
with col4:
    avg_confidence = df["doc_type_confidence"].mean() if "doc_type_confidence" in df.columns else 0
    st.metric("Avg Classification Confidence", f"{(avg_confidence or 0) * 100:.1f}%")

st.markdown("---")

# === Charts ===
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("### 📊 Document Type Distribution")
    if "doc_type" in df.columns:
        type_counts = df["doc_type"].value_counts().reset_index()
        type_counts.columns = ["Document Type", "Count"]
        fig = px.pie(
            type_counts, values="Count", names="Document Type",
            color_discrete_sequence=px.colors.sequential.Purples_r,
            hole=0.4
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white")
        )
        st.plotly_chart(fig, use_container_width=True)

with chart_col2:
    st.markdown("### 📄 Pages per Document")
    if "page_count" in df.columns and df["page_count"].notna().any():
        fig = px.bar(
            df.sort_values("page_count", ascending=False).head(10),
            x="filename", y="page_count",
            color="doc_type",
            color_discrete_sequence=px.colors.sequential.Purples_r
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            xaxis_title="Document",
            yaxis_title="Pages"
        )
        st.plotly_chart(fig, use_container_width=True)

# === Classification Confidence ===
st.markdown("### 🎯 Classification Confidence Scores")
if "doc_type_confidence" in df.columns and df["doc_type_confidence"].notna().any():
    fig = px.bar(
        df.sort_values("doc_type_confidence", ascending=True),
        x="doc_type_confidence", y="filename",
        orientation="h",
        color="doc_type_confidence",
        color_continuous_scale="Purples"
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        xaxis_title="Confidence",
        yaxis_title=""
    )
    st.plotly_chart(fig, use_container_width=True)

# === Status Overview ===
st.markdown("### ⚙️ Processing Status")
if "status" in df.columns:
    status_counts = df["status"].value_counts().reset_index()
    status_counts.columns = ["Status", "Count"]
    fig = px.bar(
        status_counts, x="Status", y="Count",
        color="Status",
        color_discrete_map={
            "ready": "#48bb78", "processing": "#ecc94b",
            "failed": "#fc8181", "uploaded": "#63b3ed"
        }
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white")
    )
    st.plotly_chart(fig, use_container_width=True)
