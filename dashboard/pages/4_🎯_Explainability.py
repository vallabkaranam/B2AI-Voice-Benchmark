"""
Page 4: Explainability (SHAP Analysis)
Global, per-disorder, and per-patient SHAP explanations.
Core deliverable per TA feedback.
"""
import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.data_loader import load_labeled_dataset, get_feature_columns
from utils.preprocessing import preprocess_features, CLINICAL_FEATURES
from utils.models import train_and_evaluate, get_available_models
from utils.shap_utils import (
    compute_shap_values, plot_shap_bar, plot_shap_per_class,
    plot_shap_beeswarm_matplotlib, plot_shap_waterfall_matplotlib,
)

st.set_page_config(page_title="Explainability", page_icon="🎯", layout="wide")
css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("# 🎯 Explainability (SHAP)")
st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
st.markdown("""
> **Clinical interpretability is prioritized** — we map acoustic features to known pathophysiology.
""")

# Load data
@st.cache_data
def get_data():
    return load_labeled_dataset(aggregate_by_participant=True)

try:
    df = get_data()
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

if "disorder_category" not in df.columns:
    st.error("Labels required for SHAP analysis.")
    st.stop()

feat_cols = get_feature_columns(df)

# Clinical feature mapping
CLINICAL_MEANING = {
    "jitterLocal_sma3nz_amean": "Vocal fold irregularity (cycle-to-cycle F0 variation)",
    "local_jitter": "Local pitch perturbation — elevated in voice disorders & PD",
    "shimmerLocaldB_sma3nz_amean": "Amplitude perturbation — airflow irregularity",
    "local_shimmer": "Cycle-to-cycle amplitude variation — elevated in respiratory conditions",
    "HNRdBACF_sma3nz_amean": "Voice clarity — lower in pathological voices",
    "mean_hnr_db": "Harmonics-to-noise ratio — signal quality of phonation",
    "F0semitoneFrom27.5Hz_sma3nz_amean": "Average pitch — sex-dependent, altered in PD",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": "Pitch variability — reduced in PD and depression",
    "mean_f0_hertz": "Fundamental frequency — primary voice characteristic",
    "cepstral_peak_prominence_mean": "Voice quality measure — reduced in breathy/rough voices",
    "loudness_sma3_amean": "Average loudness — reduced in PD (hypophonia)",
    "speaking_rate": "Words per second — slowed in neurological conditions",
    "mfcc1_sma3_amean": "Spectral envelope — captures overall vocal tract shape",
    "spectral_slope": "High vs low frequency energy balance",
    "F1frequency_sma3nz_amean": "First formant — vowel openness, oral cavity resonance",
}

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ SHAP Settings")
    model_name = st.selectbox("Model for SHAP", list(get_available_models().keys()), index=2)
    feature_mode = st.radio("Features", ["Clinical features only", "All features"])
    max_samples = st.slider("Max samples for SHAP", 50, 500, 150)

if feature_mode == "Clinical features only":
    use_feats = [f for f in CLINICAL_FEATURES if f in df.columns]
else:
    use_feats = feat_cols

X = df[use_feats].values
y = df["disorder_category"].values

# Train model + compute SHAP
if st.button("🚀 Compute SHAP Explanations"):
    with st.spinner(f"Training {model_name} and computing SHAP values..."):
        result = train_and_evaluate(X, y, model_name, test_size=0.2, use_smote=True)
        st.session_state["shap_result"] = result
        st.session_state["shap_features"] = use_feats

        shap_values, X_sample, sample_idx = compute_shap_values(
            result["pipeline"], X, use_feats, max_samples=max_samples
        )
        st.session_state["shap_values"] = shap_values
        st.session_state["shap_X_sample"] = X_sample
        st.session_state["shap_sample_idx"] = sample_idx

    st.success(f"✅ {model_name}: F1={result['f1_macro']:.4f} — SHAP computed for {len(X_sample)} samples")

# Display SHAP results
if "shap_values" in st.session_state and st.session_state["shap_values"] is not None:
    shap_values = st.session_state["shap_values"]
    X_sample = st.session_state["shap_X_sample"]
    result = st.session_state["shap_result"]
    feature_names = st.session_state["shap_features"]
    class_names = result["class_names"]

    tab1, tab2, tab3, tab4 = st.tabs(["🌍 Global", "🏥 Per-Disorder", "👤 Per-Patient", "📚 Clinical Map"])

    with tab1:
        st.markdown("### Global Feature Importance")
        fig = plot_shap_bar(shap_values, feature_names, class_names)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Beeswarm Plot")
        try:
            beeswarm_fig = plot_shap_beeswarm_matplotlib(shap_values, X_sample, feature_names)
            st.pyplot(beeswarm_fig)
        except Exception as e:
            st.warning(f"Beeswarm plot error: {e}")

    with tab2:
        st.markdown("### Per-Disorder Feature Importance")
        st.markdown("Which acoustic features are most important for classifying each disorder?")

        fig = plot_shap_per_class(shap_values, feature_names, class_names)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Cross-Disorder Comparison")
        st.markdown("Do disorders share acoustic signatures, or are features disorder-specific?")

        if isinstance(shap_values, list) and len(shap_values) > 1:
            cross_data = []
            for c_idx, c_name in enumerate(class_names):
                sv = shap_values[c_idx] if isinstance(shap_values, list) else shap_values[:, :, c_idx]
                top_idx = np.argsort(np.abs(sv).mean(axis=0))[-5:]
                for i in top_idx:
                    if i < len(feature_names):
                        cross_data.append({"Feature": feature_names[i], "Disorder": c_name,
                                           "Mean |SHAP|": np.abs(sv[:, i]).mean()})
            if cross_data:
                cross_df = pd.DataFrame(cross_data)
                import plotly.express as px
                fig = px.bar(cross_df, x="Feature", y="Mean |SHAP|", color="Disorder",
                             barmode="group", title="Top-5 Features per Disorder",
                             template="plotly_dark")
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Individual Patient Explanation")
        sample_idx_select = st.slider("Sample index", 0, len(X_sample) - 1, 0)
        class_idx_select = st.selectbox("Explain class", range(len(class_names)),
                                         format_func=lambda x: class_names[x])

        try:
            fig = plot_shap_waterfall_matplotlib(shap_values, X_sample, feature_names,
                                                  sample_idx=sample_idx_select,
                                                  class_idx=class_idx_select)
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"Waterfall plot error: {e}")

    with tab4:
        st.markdown("### 📚 Clinical Feature Mapping")
        st.markdown("Mapping acoustic features to clinical pathophysiology:")

        mapping_data = []
        for feat, meaning in CLINICAL_MEANING.items():
            if feat in feature_names:
                mapping_data.append({"Feature": feat, "Clinical Interpretation": meaning})
        if mapping_data:
            st.dataframe(pd.DataFrame(mapping_data), use_container_width=True)

        st.markdown("""
        ### Key Clinical Patterns
        - **Jitter ↑** → Vocal fold irregularity → Voice disorders, Parkinson's
        - **F0 variability ↓** → Monotone speech → PD + Depression overlap
        - **Shimmer ↑** → Amplitude perturbation → Respiratory conditions, Voice disorders
        - **HNR ↓** → Increased noise → General pathology indicator
        - **CPP ↓** → Breathy/rough voice quality → Laryngeal conditions
        - **Loudness ↓** → Hypophonia → Parkinson's disease
        - **Speaking rate ↓** → Bradykinesia → Neurological conditions
        """)
else:
    st.info("👆 Click 'Compute SHAP Explanations' to generate the analysis.")
