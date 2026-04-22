"""
ML4Health Voice Biomarker Dashboard
Main landing page and navigation.
"""
import streamlit as st
import os

st.set_page_config(
    page_title="ML4Health Voice Biomarker Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🩺 ML4Health")
    st.markdown("---")
    st.markdown("""
    **Voice Biomarker Dashboard**

    Multi-disorder classification on
    Bridge2AI-Voice v3.0.0

    ---
    **Team:**
    Diana Cristea · Abhinav Barat
    Fisayo Oke · Vallab Karanam

    **Course:** INFO 5375, Spring 2026
    """)

# Hero Section
st.markdown('<p class="hero-title">Multi-Disorder Voice Biomarker Classification</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">First ML Benchmark on Bridge2AI-Voice v3.0.0 · '
    'Explainable AI for Clinical Voice Analysis</p>',
    unsafe_allow_html=True,
)
st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# Key Metrics
try:
    from utils.data_loader import load_static_features, build_disorder_labels, find_data_paths
    paths = find_data_paths()

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("📁 Dataset", "Bridge2AI v3.0.0")
    with col2:
        st.metric("🎙️ Recordings", "32,249")
    with col3:
        st.metric("👥 Participants", "833")
    with col4:
        st.metric("📊 Features", "131")
    with col5:
        labels_df = build_disorder_labels()
        n_classes = labels_df["disorder_category"].nunique() if not labels_df.empty else 5
        st.metric("🏷️ Disorder Classes", str(n_classes))
except Exception:
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("📁 Dataset", "Bridge2AI v3.0.0")
    with col2:
        st.metric("🎙️ Recordings", "32,249")
    with col3:
        st.metric("👥 Participants", "833")
    with col4:
        st.metric("📊 Features", "131")
    with col5:
        st.metric("🏷️ Disorder Classes", "5")

st.markdown("")

# Project Description
col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("### 🎯 Project Overview")
    st.markdown("""
    This dashboard accompanies our ML4Health Final Project — the **first published ML benchmark**
    on the Bridge2AI-Voice v3.0.0 dataset.

    We address two linked problems:
    - **Classification**: Can a unified ML model discriminate among neurological, mood, respiratory,
      and voice disorders using acoustic features?
    - **Explainability**: Can SHAP analysis identify disorder-specific acoustic biomarkers that are
      clinically interpretable?

    **Navigate using the sidebar** to explore the data, run experiments, and analyze results.
    """)

with col_right:
    st.markdown("### 📑 Pages")
    st.markdown("""
    | Page | Description |
    |------|-------------|
    | 📊 **Data Explorer** | Browse the B2AI dataset, view distributions |
    | 📈 **EDA** | Correlations, violin plots, dimensionality reduction |
    | 🤖 **Classification** | Train models, compare performance |
    | 🎯 **Explainability** | SHAP analysis: global, per-disorder, per-patient |
    | 🔬 **Task Analysis** | Per-voice-task model performance |
    | 🩺 **Screening Demo** | AriaPitch-style flag system demo |
    """)

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# Three Contributions
st.markdown("### 🏆 Three Contributions")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    <div class="glass-card">
    <h4>📊 First ML Benchmark</h4>
    <p style="color:#94a3b8;">Comparative evaluation of LR, RF, XGBoost, LightGBM, and Voting Ensemble
    on Bridge2AI-Voice v3.0.0 for 5-class disorder classification.</p>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("""
    <div class="glass-card">
    <h4>🎯 SHAP Explainability</h4>
    <p style="color:#94a3b8;">Per-disorder SHAP analysis mapping acoustic features to clinical
    pathophysiology. Disorder-specific vs. shared biomarker identification.</p>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown("""
    <div class="glass-card">
    <h4>🩺 Clinical Pipeline</h4>
    <p style="color:#94a3b8;">End-to-end voice screening demo with AriaPitch-style flag system
    (green/yellow/orange/red) adapted for multi-disorder classification.</p>
    </div>
    """, unsafe_allow_html=True)
