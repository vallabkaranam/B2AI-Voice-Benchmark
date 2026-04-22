"""
SHAP Utilities
Compute and visualize SHAP explanations for trained models.
"""
import numpy as np
import pandas as pd
import shap
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOTLY_TEMPLATE = "plotly_dark"


def compute_shap_values(pipeline, X, feature_names, max_samples=200):
    """
    Compute SHAP values for a trained pipeline.
    Extracts the classifier from the pipeline and uses TreeExplainer or KernelExplainer.
    """
    classifier = pipeline.named_steps["classifier"]
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]

    # Transform features through imputer and scaler
    X_processed = scaler.transform(imputer.transform(X))

    # Subsample for speed
    if len(X_processed) > max_samples:
        idx = np.random.RandomState(42).choice(len(X_processed), max_samples, replace=False)
        X_sample = X_processed[idx]
    else:
        X_sample = X_processed
        idx = np.arange(len(X_processed))

    # Choose appropriate explainer
    model_type = type(classifier).__name__
    try:
        if model_type in ["RandomForestClassifier", "XGBClassifier", "LGBMClassifier",
                          "GradientBoostingClassifier"]:
            explainer = shap.TreeExplainer(classifier)
        elif model_type == "VotingClassifier":
            # Use KernelExplainer for voting ensemble
            explainer = shap.KernelExplainer(classifier.predict_proba, X_sample[:50])
        else:
            explainer = shap.KernelExplainer(classifier.predict_proba, X_sample[:50])

        shap_values = explainer.shap_values(X_sample)
    except Exception as e:
        st.warning(f"SHAP computation failed: {e}")
        return None, None, None

    return shap_values, X_sample, idx


def plot_shap_bar(shap_values, feature_names, class_names=None, top_n=20,
                  title="Global Feature Importance (SHAP)"):
    """Plot top-N features by mean |SHAP value|."""
    # Handle multi-class: shap_values is list of arrays
    if isinstance(shap_values, list):
        mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    elif len(shap_values.shape) == 3:
        mean_abs = np.abs(shap_values).mean(axis=(0, 2))
    else:
        mean_abs = np.abs(shap_values).mean(axis=0)

    # Create sorted DataFrame
    importance_df = pd.DataFrame({
        "Feature": feature_names[:len(mean_abs)],
        "Mean |SHAP|": mean_abs[:len(feature_names)],
    }).sort_values("Mean |SHAP|", ascending=True).tail(top_n)

    fig = px.bar(
        importance_df, x="Mean |SHAP|", y="Feature", orientation="h",
        title=title, template=PLOTLY_TEMPLATE,
        color="Mean |SHAP|", color_continuous_scale="Purples",
    )
    fig.update_layout(height=max(400, top_n * 25), coloraxis_showscale=False)
    return fig


def plot_shap_per_class(shap_values, feature_names, class_names, top_n=10,
                        title="Per-Disorder Feature Importance"):
    """Plot SHAP feature importance per disorder class."""
    if isinstance(shap_values, list):
        n_classes = len(shap_values)
    elif len(shap_values.shape) == 3:
        n_classes = shap_values.shape[2]
    else:
        return None

    rows = []
    for c in range(min(n_classes, len(class_names))):
        if isinstance(shap_values, list):
            sv = shap_values[c]
        else:
            sv = shap_values[:, :, c]
        mean_abs = np.abs(sv).mean(axis=0)
        top_idx = np.argsort(mean_abs)[-top_n:]
        for i in top_idx:
            if i < len(feature_names):
                rows.append({
                    "Feature": feature_names[i],
                    "Mean |SHAP|": mean_abs[i],
                    "Disorder": class_names[c],
                })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    fig = px.bar(
        df, x="Mean |SHAP|", y="Feature", color="Disorder",
        facet_col="Disorder", facet_col_wrap=3,
        title=title, template=PLOTLY_TEMPLATE,
        height=500, color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(showlegend=False)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    return fig


def plot_shap_beeswarm_matplotlib(shap_values, X_sample, feature_names, class_idx=0):
    """Generate a matplotlib beeswarm plot (rendered as image in Streamlit)."""
    if isinstance(shap_values, list):
        sv = shap_values[class_idx]
    elif len(shap_values.shape) == 3:
        sv = shap_values[:, :, class_idx]
    else:
        sv = shap_values

    fig, ax = plt.subplots(figsize=(10, 8))
    plt.style.use("dark_background")
    shap.summary_plot(
        sv, X_sample,
        feature_names=feature_names[:sv.shape[1]],
        plot_type="dot", show=False, max_display=20,
    )
    plt.title("SHAP Beeswarm Plot", fontsize=14, color="white")
    plt.tight_layout()
    return fig


def plot_shap_waterfall_matplotlib(shap_values, X_sample, feature_names,
                                   sample_idx=0, class_idx=0, base_value=None):
    """Generate a waterfall plot for a single prediction."""
    if isinstance(shap_values, list):
        sv = shap_values[class_idx][sample_idx]
    elif len(shap_values.shape) == 3:
        sv = shap_values[sample_idx, :, class_idx]
    else:
        sv = shap_values[sample_idx]

    if base_value is None:
        base_value = 0.0

    explanation = shap.Explanation(
        values=sv[:len(feature_names)],
        base_values=base_value,
        data=X_sample[sample_idx, :len(feature_names)],
        feature_names=feature_names[:len(sv)],
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    plt.style.use("dark_background")
    shap.plots.waterfall(explanation, show=False, max_display=15)
    plt.title("Individual Prediction Explanation", fontsize=14, color="white")
    plt.tight_layout()
    return fig
