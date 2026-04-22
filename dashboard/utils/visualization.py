"""
Visualization Utility
Plotly-based interactive charts for the Streamlit dashboard.
Inspired by ariapitch server/services/visualization.py patterns.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots

# Color palette
CATEGORY_COLORS = {
    "Voice": "#8b5cf6",
    "Neurological": "#3b82f6",
    "Mood": "#f59e0b",
    "Respiratory": "#10b981",
    "Control": "#6b7280",
}

FLAG_COLORS = {"green": "#10b981", "yellow": "#f59e0b", "orange": "#f97316", "red": "#ef4444"}

PLOTLY_TEMPLATE = "plotly_dark"


def plot_class_distribution(labels: pd.Series, title="Disorder Category Distribution"):
    counts = labels.value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    fig = px.bar(
        counts, x="Category", y="Count", color="Category",
        color_discrete_map=CATEGORY_COLORS, title=title,
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Participants")
    return fig


def plot_feature_distribution(df, feature, color_col=None, title=None):
    if title is None:
        title = f"Distribution of {feature}"
    if color_col and color_col in df.columns:
        fig = px.histogram(
            df, x=feature, color=color_col, marginal="box",
            color_discrete_map=CATEGORY_COLORS, title=title,
            template=PLOTLY_TEMPLATE, barmode="overlay", opacity=0.7,
        )
    else:
        fig = px.histogram(
            df, x=feature, marginal="box", title=title,
            template=PLOTLY_TEMPLATE, opacity=0.8,
            color_discrete_sequence=["#8b5cf6"],
        )
    return fig


def plot_violin_comparison(df, feature, category_col="disorder_category", title=None):
    if title is None:
        title = f"{feature} by Disorder Category"
    fig = px.violin(
        df, x=category_col, y=feature, color=category_col, box=True, points="outliers",
        color_discrete_map=CATEGORY_COLORS, title=title,
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(showlegend=False, xaxis_title="")
    return fig


def plot_correlation_heatmap(df, features=None, title="Feature Correlation Matrix"):
    if features is None:
        features = df.select_dtypes(include=[np.number]).columns[:30].tolist()
    corr = df[features].corr()
    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto", title=title,
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(width=900, height=800)
    return fig


def plot_dimensionality_reduction(embedding, labels, method="UMAP", title=None):
    if title is None:
        title = f"{method} Projection by Disorder Category"
    plot_df = pd.DataFrame({
        f"{method}_1": embedding[:, 0],
        f"{method}_2": embedding[:, 1],
        "Category": labels,
    })
    fig = px.scatter(
        plot_df, x=f"{method}_1", y=f"{method}_2", color="Category",
        color_discrete_map=CATEGORY_COLORS, title=title,
        template=PLOTLY_TEMPLATE, opacity=0.7,
    )
    fig.update_traces(marker=dict(size=5))
    return fig


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix"):
    fig = px.imshow(
        cm, text_auto=True, x=class_names, y=class_names,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        color_continuous_scale="Purples", title=title,
        template=PLOTLY_TEMPLATE,
    )
    return fig


def plot_roc_curves(results_list, title="ROC Curves (One-vs-Rest)"):
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    fig = go.Figure()
    colors = px.colors.qualitative.Set2

    for i, result in enumerate(results_list):
        if "error" in result or result.get("y_prob") is None:
            continue
        y_test = result["y_test"]
        y_prob = result["y_prob"]
        n_classes = len(result["class_names"])

        y_bin = label_binarize(y_test, classes=list(range(n_classes)))
        fpr_macro, tpr_macro = [], []

        for c in range(n_classes):
            if y_bin.shape[1] > c:
                fpr, tpr, _ = roc_curve(y_bin[:, c], y_prob[:, c])
                fpr_macro.append(fpr)
                tpr_macro.append(tpr)

        # Macro-average
        all_fpr = np.unique(np.concatenate(fpr_macro))
        mean_tpr = np.zeros_like(all_fpr)
        for fpr, tpr in zip(fpr_macro, tpr_macro):
            mean_tpr += np.interp(all_fpr, fpr, tpr)
        mean_tpr /= n_classes
        macro_auc = auc(all_fpr, mean_tpr)

        fig.add_trace(go.Scatter(
            x=all_fpr, y=mean_tpr, mode="lines",
            name=f"{result['model_name']} (AUC={macro_auc:.3f})",
            line=dict(color=colors[i % len(colors)], width=2),
        ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random",
        line=dict(color="gray", dash="dash", width=1),
    ))
    fig.update_layout(
        title=title, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        template=PLOTLY_TEMPLATE, legend=dict(x=0.55, y=0.05),
    )
    return fig


def plot_model_comparison_table(results_list):
    rows = []
    for r in results_list:
        if "error" in r:
            continue
        rows.append({
            "Model": r["model_name"],
            "Accuracy": f"{r['accuracy']:.4f}",
            "Precision": f"{r['precision_macro']:.4f}",
            "Recall": f"{r['recall_macro']:.4f}",
            "F1 (macro)": f"{r['f1_macro']:.4f}",
            "AUC-ROC": f"{r['auc_roc']:.4f}" if r['auc_roc'] else "N/A",
            "CV F1": f"{r['cv_f1_mean']:.4f}±{r['cv_f1_std']:.4f}" if r.get('cv_f1_mean') else "N/A",
            "Train Time": f"{r['train_time_sec']:.1f}s",
        })
    return pd.DataFrame(rows)


def plot_radar_chart(feature_values, feature_names, reference_values=None,
                     title="Patient Feature Profile"):
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=list(feature_values) + [feature_values[0]],
        theta=list(feature_names) + [feature_names[0]],
        fill="toself", name="Patient", fillcolor="rgba(139,92,246,0.3)",
        line=dict(color="#8b5cf6", width=2),
    ))
    if reference_values is not None:
        fig.add_trace(go.Scatterpolar(
            r=list(reference_values) + [reference_values[0]],
            theta=list(feature_names) + [feature_names[0]],
            fill="toself", name="Healthy Baseline", fillcolor="rgba(107,114,128,0.15)",
            line=dict(color="#6b7280", width=1, dash="dash"),
        ))
    fig.update_layout(
        polar=dict(bgcolor="rgba(0,0,0,0)"),
        template=PLOTLY_TEMPLATE, title=title, showlegend=True,
    )
    return fig


def plot_flag_indicator(probability_percent):
    """Generate a flag color based on probability (ariapitch pattern)."""
    if probability_percent >= 75:
        return "red", "See a Specialist"
    elif probability_percent >= 50:
        return "orange", "Worth Monitoring"
    elif probability_percent >= 25:
        return "yellow", "Minor Variations"
    else:
        return "green", "Healthy"
