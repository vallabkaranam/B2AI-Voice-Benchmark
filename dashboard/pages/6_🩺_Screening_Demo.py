"""
Page 6: Screening Demo
AriaPitch-style flag system adapted for multi-disorder classification.
"""
import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.data_loader import load_labeled_dataset, get_feature_columns
from utils.preprocessing import preprocess_features, CLINICAL_FEATURES
from utils.models import train_and_evaluate
from utils.visualization import plot_radar_chart, plot_flag_indicator, FLAG_COLORS

st.set_page_config(page_title="Screening Demo", page_icon="🩺", layout="wide")
css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("# 🩺 Voice Screening Demo")
st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

st.warning("⚠️ **Disclaimer**: This tool is for research and educational purposes only. "
           "It does NOT constitute medical diagnosis. Consult a healthcare professional for clinical evaluation.")

# Load data and train model
@st.cache_data
def get_data():
    return load_labeled_dataset(aggregate_by_participant=True)

@st.cache_resource
def get_trained_model(_X, _y):
    result = train_and_evaluate(_X, _y, "XGBoost", test_size=0.2, use_smote=True)
    return result

# Sidebar - Model Upload
with st.sidebar:
    st.markdown("### 📥 Model Loading")
    uploaded_model = st.file_uploader("Upload trained model (.joblib)", type=["joblib"])

try:
    if uploaded_model:
        import joblib
        model_data = joblib.load(uploaded_model)
        result = {
            "pipeline": model_data["pipeline"],
            "label_encoder": model_data["label_encoder"],
            "class_names": model_data["class_names"],
            "model_name": "Uploaded Model",
            "f1_macro": model_data.get("metrics", {}).get("f1_macro", 0.0)
        }
        df = get_data() # Still need features for radar chart baselines
    else:
        df = get_data()
        if "disorder_category" not in df.columns:
            st.error("Labels required for screening demo.")
            st.stop()

        feat_cols = get_feature_columns(df)
        X = df[feat_cols].values
        y = df["disorder_category"].values

        # Train model
        with st.spinner("Preparing screening model..."):
            result = get_trained_model(X, y)

except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

class_names = result["class_names"]
feat_cols = get_feature_columns(df)
clinical_feats = [f for f in CLINICAL_FEATURES if f in df.columns]

st.success(f"Model ready — {result['model_name']} (F1={result['f1_macro']:.4f})")

st.markdown("---")

# Input mode
input_mode = st.radio("Input Method", ["Select from dataset", "Manual feature input"], horizontal=True)

if input_mode == "Select from dataset":
    # Random participant selection
    participants = df["participant_id"].unique()
    selected_pid = st.selectbox("Select Participant", participants[:50])

    sample = df[df["participant_id"] == selected_pid].iloc[0]
    X_input = sample[feat_cols].values.reshape(1, -1)
    true_label = sample.get("disorder_category", "Unknown")

    st.markdown(f"**True label**: {true_label}")

else:
    st.markdown("### Enter Feature Values")
    st.markdown("Provide values for key clinical features:")

    input_values = {}
    cols = st.columns(3)
    key_feats = clinical_feats[:12]
    for i, feat in enumerate(key_feats):
        with cols[i % 3]:
            median_val = float(df[feat].median()) if feat in df.columns else 0.0
            input_values[feat] = st.number_input(feat, value=median_val, format="%.4f", key=f"input_{feat}")

    # Fill remaining features with median
    full_input = {}
    for feat in feat_cols:
        if feat in input_values:
            full_input[feat] = input_values[feat]
        else:
            full_input[feat] = float(df[feat].median()) if feat in df.columns else 0.0

    X_input = np.array([list(full_input.values())]).reshape(1, -1)
    true_label = None

# Predict
if st.button("🔍 Screen Voice"):
    pipeline = result["pipeline"]
    le = result["label_encoder"]

    pred_proba = pipeline.predict_proba(X_input)[0]
    pred_class_idx = np.argmax(pred_proba)
    pred_class = class_names[pred_class_idx]
    pred_confidence = pred_proba[pred_class_idx] * 100

    # Flag (ariapitch pattern)
    if pred_class == "Control":
        disorder_prob = (1 - pred_proba[list(class_names).index("Control")]) * 100 if "Control" in list(class_names) else 0
    else:
        disorder_prob = pred_confidence

    flag_color, flag_text = plot_flag_indicator(disorder_prob)

    # Display results
    st.markdown("---")

    col1, col2, col3 = st.columns([2, 1, 2])

    with col1:
        st.markdown("### Prediction")
        st.markdown(f"""
        <div class="glass-card" style="text-align:center;">
            <h2 style="color:{FLAG_COLORS[flag_color]}; margin:0;">
                {'🟢' if flag_color == 'green' else '🟡' if flag_color == 'yellow' else '🟠' if flag_color == 'orange' else '🔴'}
                {flag_text}
            </h2>
            <p style="color:#94a3b8; margin-top:8px;">
                Predicted: <strong>{pred_class}</strong> ({pred_confidence:.1f}% confidence)
            </p>
        </div>
        """, unsafe_allow_html=True)

        if true_label:
            correct = "✅" if pred_class == true_label else "❌"
            st.markdown(f"**True label**: {true_label} {correct}")

    with col2:
        st.markdown("### Class Probabilities")
        for i, (cls, prob) in enumerate(zip(class_names, pred_proba)):
            bar_color = "#8b5cf6" if i == pred_class_idx else "#374151"
            st.markdown(f"**{cls}**: {prob*100:.1f}%")
            st.progress(float(prob))

    with col3:
        st.markdown("### Feature Profile")
        # Radar chart with key clinical features
        radar_feats = [f for f in clinical_feats[:8] if f in df.columns]
        if radar_feats:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            all_vals = df[radar_feats].values
            scaler.fit(all_vals)

            patient_vals = scaler.transform(X_input[:, [feat_cols.index(f) for f in radar_feats if f in feat_cols]])
            control_mask = df["disorder_category"] == "Control"
            if control_mask.any():
                healthy_vals = scaler.transform(df[control_mask][radar_feats].mean().values.reshape(1, -1))
                fig = plot_radar_chart(patient_vals[0], radar_feats, healthy_vals[0])
            else:
                fig = plot_radar_chart(patient_vals[0], radar_feats)
            st.plotly_chart(fig, use_container_width=True)

    # Recommendations (adapted from ariapitch explanation.py)
    st.markdown("---")
    st.markdown("### 📋 Recommendations")
    recommendations = {
        "green": "Voice characteristics are within normal ranges. No immediate action needed. "
                 "Continue regular health checkups.",
        "yellow": "Minor variations detected in some voice parameters. These could be due to "
                  "environmental factors, fatigue, or temporary conditions. Monitor and re-evaluate if persistent.",
        "orange": "Notable deviations in voice characteristics detected. Consider scheduling a consultation "
                  "with a healthcare professional, particularly if you have other symptoms.",
        "red": "Significant deviations detected across multiple voice parameters. We strongly recommend "
               "consulting with a specialist (otolaryngologist, neurologist, or psychiatrist depending on "
               "the predicted category) for further evaluation.",
    }
    st.info(recommendations[flag_color])
