"""
Page 5: Task Analysis
Per-voice-task-type model performance and feature importance.
"""
import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.data_loader import load_static_features, build_disorder_labels, get_feature_columns
from utils.preprocessing import preprocess_features
from utils.models import train_and_evaluate
import plotly.express as px

st.set_page_config(page_title="Task Analysis", page_icon="🔬", layout="wide")
css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("# 🔬 Per-Task-Type Analysis")
st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
st.markdown("Which voice tasks are most diagnostically informative?")

# Load raw (non-aggregated) data
@st.cache_data
def get_raw_data():
    raw = load_static_features()
    labels = build_disorder_labels()
    if labels.empty:
        return raw, labels
    raw["participant_id"] = raw["participant_id"].astype(str)
    labels["participant_id"] = labels["participant_id"].astype(str)
    merged = raw.merge(labels[["participant_id", "disorder_category"]], on="participant_id", how="inner")
    return merged, labels

try:
    df, labels = get_raw_data()
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

if "task_name" not in df.columns or "disorder_category" not in df.columns:
    st.error("Task names and disorder labels required.")
    st.stop()

feat_cols = get_feature_columns(df)

# Task type overview
task_counts = df["task_name"].value_counts()
st.markdown("### Task Type Distribution (Labeled Recordings)")
fig = px.bar(
    task_counts.reset_index(), x="task_name", y="count",
    title="Recordings per Task Type", template="plotly_dark",
    color_discrete_sequence=["#8b5cf6"],
)
fig.update_layout(xaxis_tickangle=-45, xaxis_title="", yaxis_title="Count")
st.plotly_chart(fig, use_container_width=True)

# Select tasks to compare
available_tasks = task_counts[task_counts >= 50].index.tolist()
selected_tasks = st.multiselect(
    "Select task types to compare (min 50 recordings each)",
    available_tasks, default=available_tasks[:5],
)

if selected_tasks and st.button("🚀 Run Per-Task Classification"):
    results = []
    progress = st.progress(0)

    for i, task in enumerate(selected_tasks):
        task_df = df[df["task_name"] == task]

        if task_df["disorder_category"].nunique() < 2:
            results.append({"Task": task, "N": len(task_df), "Classes": task_df["disorder_category"].nunique(),
                            "F1 (macro)": "N/A", "Accuracy": "N/A", "Note": "< 2 classes"})
            continue

        X_task = task_df[feat_cols].values
        y_task = task_df["disorder_category"].values

        try:
            result = train_and_evaluate(X_task, y_task, "XGBoost", test_size=0.2, use_smote=True)
            results.append({
                "Task": task,
                "N": len(task_df),
                "Classes": task_df["disorder_category"].nunique(),
                "F1 (macro)": f"{result['f1_macro']:.4f}",
                "Accuracy": f"{result['accuracy']:.4f}",
                "AUC-ROC": f"{result['auc_roc']:.4f}" if result.get("auc_roc") else "N/A",
            })
        except Exception as e:
            results.append({"Task": task, "N": len(task_df), "Error": str(e)})

        progress.progress((i + 1) / len(selected_tasks))

    results_df = pd.DataFrame(results)
    st.markdown("### Per-Task Model Performance (XGBoost)")
    st.dataframe(results_df, use_container_width=True)

    # Bar chart of F1 by task
    numeric_results = results_df[results_df["F1 (macro)"] != "N/A"].copy()
    if not numeric_results.empty:
        numeric_results["F1_num"] = numeric_results["F1 (macro)"].astype(float)
        numeric_results = numeric_results.sort_values("F1_num", ascending=True)

        fig = px.bar(
            numeric_results, x="F1_num", y="Task", orientation="h",
            title="Per-Task Classification Performance (F1 macro)",
            template="plotly_dark", color="F1_num",
            color_continuous_scale="Purples",
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="F1 (macro)")
        st.plotly_chart(fig, use_container_width=True)

        best_task = numeric_results.iloc[-1]["Task"]
        st.success(f"🏆 Most diagnostically informative task: **{best_task}** "
                   f"(F1={numeric_results.iloc[-1]['F1_num']:.4f})")
