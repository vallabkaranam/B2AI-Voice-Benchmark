"""
Page 3: Classification
Train models, compare performance, view confusion matrices and ROC curves.
"""
import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.data_loader import load_labeled_dataset, get_feature_columns
from utils.preprocessing import preprocess_features, CLINICAL_FEATURES
from utils.models import get_available_models, train_and_evaluate, train_all_models, save_model
from utils.visualization import (
    plot_confusion_matrix, plot_roc_curves, plot_model_comparison_table,
)

st.set_page_config(page_title="Classification", page_icon="🤖", layout="wide")
css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("# 🤖 Classification")
st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# Load data
@st.cache_data
def get_data():
    return load_labeled_dataset(aggregate_by_participant=True)

try:
    df = get_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

if "disorder_category" not in df.columns:
    st.error("No disorder labels found. Cannot perform classification.")
    st.stop()

feat_cols = get_feature_columns(df)

# Sidebar controls
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    feature_mode = st.radio("Features", ["All features", "Clinical features only"])
    use_smote = st.checkbox("SMOTE oversampling", value=True)
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)

    st.markdown("---")
    approach = st.radio("Classification Approach", ["Flat 5-class", "Hierarchical"])

    st.markdown("---")
    model_names = list(get_available_models().keys())
    run_mode = st.radio("Run Mode", ["Single model", "Compare all models"])
    if run_mode == "Single model":
        selected_model = st.selectbox("Model", model_names)

# Prepare features
if feature_mode == "Clinical features only":
    use_feats = [f for f in CLINICAL_FEATURES if f in df.columns]
else:
    use_feats = feat_cols

X = df[use_feats].values
y = df["disorder_category"].values

# Handle hierarchical
if approach == "Hierarchical":
    st.markdown("### Hierarchical Classification")
    st.markdown("**Level 1**: Disorder vs Control → **Level 2**: Among disorders")
    y_binary = np.where(y == "Control", "Control", "Disorder")

    st.markdown("#### Level 1: Disorder vs Control")
    if st.button("🚀 Train Level 1", key="train_l1"):
        with st.spinner("Training Level 1 (binary)..."):
            result = train_and_evaluate(X, y_binary, selected_model if run_mode == "Single model" else "XGBoost",
                                         test_size, use_smote)
        st.success(f"Level 1 — {result['model_name']}: F1={result['f1_macro']:.4f}, Acc={result['accuracy']:.4f}")

        col1, col2 = st.columns(2)
        with col1:
            fig = plot_confusion_matrix(result["confusion_matrix"], result["class_names"],
                                        "Level 1 Confusion Matrix")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            report_df = pd.DataFrame(result["classification_report"]).T
            st.dataframe(report_df.round(4), use_container_width=True)

    st.markdown("#### Level 2: Among Disorders")
    disorder_mask = y != "Control"
    X_disorders = X[disorder_mask]
    y_disorders = y[disorder_mask]

    if st.button("🚀 Train Level 2", key="train_l2"):
        with st.spinner("Training Level 2 (4-class disorders)..."):
            result2 = train_and_evaluate(X_disorders, y_disorders,
                                          selected_model if run_mode == "Single model" else "XGBoost",
                                          test_size, use_smote)
        st.success(f"Level 2 — {result2['model_name']}: F1={result2['f1_macro']:.4f}")

        col1, col2 = st.columns(2)
        with col1:
            fig = plot_confusion_matrix(result2["confusion_matrix"], result2["class_names"],
                                        "Level 2 Confusion Matrix")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            report_df = pd.DataFrame(result2["classification_report"]).T
            st.dataframe(report_df.round(4), use_container_width=True)

else:
    # Flat 5-class
    st.markdown("### Flat 5-Class Classification")

    if run_mode == "Single model":
        if st.button(f"🚀 Train {selected_model}"):
            with st.spinner(f"Training {selected_model}..."):
                result = train_and_evaluate(X, y, selected_model, test_size, use_smote)

            st.session_state["last_result"] = result
            st.session_state.setdefault("all_results", []).append(result)

            # Metrics
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Accuracy", f"{result['accuracy']:.4f}")
            with col2:
                st.metric("F1 (macro)", f"{result['f1_macro']:.4f}")
            with col3:
                st.metric("Precision", f"{result['precision_macro']:.4f}")
            with col4:
                st.metric("Recall", f"{result['recall_macro']:.4f}")
            with col5:
                auc = result['auc_roc']
                st.metric("AUC-ROC", f"{auc:.4f}" if auc else "N/A")

            # CV score
            if result.get("cv_f1_mean"):
                st.info(f"5-fold CV F1: {result['cv_f1_mean']:.4f} ± {result['cv_f1_std']:.4f}")

            col1, col2 = st.columns(2)
            with col1:
                fig = plot_confusion_matrix(result["confusion_matrix"], result["class_names"])
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                report_df = pd.DataFrame(result["classification_report"]).T
                st.dataframe(report_df.round(4), use_container_width=True)

            # Save model option
            if st.button("💾 Save Model"):
                save_path = os.path.join(os.path.dirname(__file__), "..", "best_model.joblib")
                save_model(result, save_path)
                st.success(f"Model saved to {save_path}")
    else:
        if st.button("🚀 Train & Compare All Models"):
            with st.spinner("Training all models... This may take a few minutes."):
                results = train_all_models(X, y, test_size, use_smote)

            st.session_state["all_results"] = results
            valid_results = [r for r in results if "error" not in r]

            # Comparison table
            st.markdown("### 📊 Model Comparison")
            comp_df = plot_model_comparison_table(valid_results)
            st.dataframe(comp_df, use_container_width=True)

            # Find best model
            if valid_results:
                best = max(valid_results, key=lambda r: r["f1_macro"])
                st.success(f"🏆 Best model: **{best['model_name']}** (F1={best['f1_macro']:.4f})")

            # ROC curves
            st.markdown("### ROC Curves")
            fig = plot_roc_curves(valid_results)
            st.plotly_chart(fig, use_container_width=True)

            # Confusion matrices
            st.markdown("### Confusion Matrices")
            cols = st.columns(min(len(valid_results), 3))
            for i, r in enumerate(valid_results[:3]):
                with cols[i]:
                    fig = plot_confusion_matrix(r["confusion_matrix"], r["class_names"],
                                                title=r["model_name"])
                    st.plotly_chart(fig, use_container_width=True)

            # Errors
            error_results = [r for r in results if "error" in r]
            if error_results:
                st.warning(f"{len(error_results)} model(s) failed:")
                for r in error_results:
                    st.text(f"  {r['model_name']}: {r['error']}")
