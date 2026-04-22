"""
Page 1: Data Explorer
Browse the B2AI dataset, view statistics, filter by task type and disorder.
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.data_loader import (
    load_static_features, build_disorder_labels, load_demographics,
    load_labeled_dataset, find_data_paths, get_feature_columns, META_COLS,
)
from utils.visualization import plot_class_distribution, plot_feature_distribution

st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")

# Load CSS
css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("# 📊 Data Explorer")
st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# Data Source Selection
st.sidebar.markdown("### 📥 Data Source")
data_mode = st.sidebar.radio("Load from:", ["Auto-detect (Workspace)", "Manual Upload (.tsv)"])

# Load data
try:
    if data_mode == "Auto-detect (Workspace)":
        raw_df = load_static_features()
        labels_df = build_disorder_labels()
        demo_df = load_demographics()
    else:
        st.sidebar.info("Upload files to override defaults")
        features_file = st.sidebar.file_uploader("Upload static_features.tsv", type=["tsv"])
        diagnosis_files = st.sidebar.file_uploader("Upload diagnosis TSVs", type=["tsv"], accept_multiple_files=True)
        demo_file = st.sidebar.file_uploader("Upload demographics.tsv", type=["tsv"])

        if features_file:
            raw_df = pd.read_csv(features_file, sep="\t")
        else:
            raw_df = load_static_features()

        if diagnosis_files:
            # Process uploaded diagnosis files
            from utils.data_loader import DIAGNOSIS_TO_CATEGORY
            records = []
            for f in diagnosis_files:
                name = os.path.splitext(f.name)[0]
                cat = DIAGNOSIS_TO_CATEGORY.get(name)
                if cat:
                    d_df = pd.read_csv(f, sep="\t")
                    if "participant_id" in d_df.columns:
                        for pid in d_df["participant_id"].unique():
                            records.append({"participant_id": str(pid), "diagnosis": name, "disorder_category": cat})
            labels_df = pd.DataFrame(records)
            if not labels_df.empty:
                priority = {"Control": 0, "Mood": 2, "Respiratory": 3, "Neurological": 4, "Voice": 5}
                labels_df["priority"] = labels_df["disorder_category"].map(priority).fillna(1)
                labels_df = labels_df.sort_values("priority", ascending=False).drop_duplicates(subset="participant_id", keep="first")
            else:
                labels_df = pd.DataFrame(columns=["participant_id", "diagnosis", "disorder_category"])
        else:
            labels_df = build_disorder_labels()

        if demo_file:
            demo_df = pd.read_csv(demo_file, sep="\t")
        else:
            demo_df = load_demographics()

except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📋 Overview", "🏷️ Labels", "👤 Demographics", "🔍 Browse"])

with tab1:
    st.markdown("### Dataset Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Recordings", f"{len(raw_df):,}")
    with col2:
        st.metric("Unique Participants", f"{raw_df['participant_id'].nunique():,}")
    with col3:
        feat_cols = get_feature_columns(raw_df)
        st.metric("Feature Columns", len(feat_cols))
    with col4:
        st.metric("Task Types", raw_df["task_name"].nunique() if "task_name" in raw_df.columns else "N/A")

    st.markdown("### Feature Statistics")
    numeric_df = raw_df[feat_cols]
    stats = numeric_df.describe().T
    stats["null_count"] = numeric_df.isnull().sum()
    stats["null_pct"] = (stats["null_count"] / len(numeric_df) * 100).round(2)
    st.dataframe(stats, use_container_width=True, height=400)

    st.markdown("### Task Type Distribution")
    if "task_name" in raw_df.columns:
        task_counts = raw_df["task_name"].value_counts().reset_index()
        task_counts.columns = ["Task", "Count"]
        import plotly.express as px
        fig = px.bar(task_counts.head(20), x="Task", y="Count", title="Top 20 Task Types",
                     template="plotly_dark", color_discrete_sequence=["#8b5cf6"])
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown("### Disorder Category Labels")
    if labels_df.empty:
        st.warning("No diagnosis labels found. Check phenotype/diagnosis/ directory.")
    else:
        col1, col2 = st.columns([2, 3])
        with col1:
            cat_counts = labels_df["disorder_category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Labeled Participants"]
            st.dataframe(cat_counts, use_container_width=True)

            st.markdown(f"**Total labeled participants:** {len(labels_df)}")
            st.markdown(f"**Unique diagnoses:** {labels_df['diagnosis'].nunique()}")

        with col2:
            fig = plot_class_distribution(labels_df["disorder_category"])
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Per-Diagnosis Breakdown")
        diag_counts = labels_df["diagnosis"].value_counts().reset_index()
        diag_counts.columns = ["Diagnosis", "Count"]
        diag_counts = diag_counts.merge(
            labels_df[["diagnosis", "disorder_category"]].drop_duplicates(),
            left_on="Diagnosis", right_on="diagnosis"
        ).drop(columns=["diagnosis"])
        st.dataframe(diag_counts, use_container_width=True)

with tab3:
    st.markdown("### Demographics")
    if demo_df.empty:
        st.info("Demographics file not found.")
    else:
        st.dataframe(demo_df.head(50), use_container_width=True)
        if "sex_at_birth" in demo_df.columns:
            import plotly.express as px
            sex_counts = demo_df["sex_at_birth"].value_counts().reset_index()
            sex_counts.columns = ["Sex", "Count"]
            fig = px.pie(sex_counts, values="Count", names="Sex", title="Sex at Birth",
                         template="plotly_dark", color_discrete_sequence=["#8b5cf6", "#667eea", "#94a3b8"])
            st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown("### Browse Raw Data")
    # Filters
    col1, col2 = st.columns(2)
    with col1:
        if "task_name" in raw_df.columns:
            tasks = ["All"] + sorted(raw_df["task_name"].unique().tolist())
            selected_task = st.selectbox("Filter by Task Type", tasks)
    with col2:
        selected_feature = st.selectbox("Feature Distribution", feat_cols[:50])

    filtered = raw_df.copy()
    if "task_name" in raw_df.columns and selected_task != "All":
        filtered = filtered[filtered["task_name"] == selected_task]

    st.markdown(f"**Showing {len(filtered):,} recordings**")
    st.dataframe(filtered.head(200), use_container_width=True, height=300)

    if selected_feature:
        fig = plot_feature_distribution(filtered, selected_feature)
        st.plotly_chart(fig, use_container_width=True)
