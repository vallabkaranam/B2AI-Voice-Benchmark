"""
Page 2: Exploratory Data Analysis
Correlations, violin plots, dimensionality reduction (PCA/UMAP).
"""
import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.data_loader import load_labeled_dataset, get_feature_columns, get_feature_families
from utils.preprocessing import preprocess_features, CLINICAL_FEATURES
from utils.visualization import (
    plot_correlation_heatmap, plot_violin_comparison,
    plot_dimensionality_reduction, PLOTLY_TEMPLATE,
)

st.set_page_config(page_title="EDA", page_icon="📈", layout="wide")
css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("# 📈 Exploratory Data Analysis")
st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# Load labeled dataset
@st.cache_data
def get_data():
    return load_labeled_dataset(aggregate_by_participant=True)

try:
    df = get_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

if "disorder_category" not in df.columns:
    st.warning("No disorder labels found. Showing feature-only EDA.")

feat_cols = get_feature_columns(df)

tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "🔗 Correlations", "🌐 Dim. Reduction", "📐 Statistics"])

with tab1:
    st.markdown("### Feature Distributions by Disorder Category")
    families = get_feature_families()
    family_names = list(families.keys())
    selected_family = st.selectbox("Feature Family", family_names)

    available_feats = [f for f in families[selected_family] if f in df.columns]
    if not available_feats:
        st.info(f"No features from '{selected_family}' found in the dataset.")
    else:
        cols = st.columns(min(len(available_feats), 2))
        for i, feat in enumerate(available_feats[:4]):
            with cols[i % 2]:
                if "disorder_category" in df.columns:
                    fig = plot_violin_comparison(df, feat)
                else:
                    import plotly.express as px
                    fig = px.histogram(df, x=feat, template=PLOTLY_TEMPLATE, marginal="box")
                st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown("### Feature Correlation Matrix")
    n_features = st.slider("Number of features to show", 10, min(len(feat_cols), 50), 25)

    corr_mode = st.radio("Feature selection", ["All features", "Clinical features only"], horizontal=True)
    if corr_mode == "Clinical features only":
        sel_feats = [f for f in CLINICAL_FEATURES if f in df.columns][:n_features]
    else:
        sel_feats = feat_cols[:n_features]

    fig = plot_correlation_heatmap(df, sel_feats)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    > **Key observation**: Jitter variants are highly intercorrelated (r > 0.85), as are shimmer variants
    > (r > 0.80), confirming within-family redundancy that motivates dimensionality reduction.
    """)

with tab3:
    st.markdown("### Dimensionality Reduction")
    method = st.radio("Method", ["PCA", "UMAP"], horizontal=True)

    X, used_feats, _, _ = preprocess_features(df, feat_cols)

    if method == "PCA":
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=42)
        embedding = pca.fit_transform(X)
        st.markdown(f"**Explained variance**: PC1={pca.explained_variance_ratio_[0]:.3f}, "
                    f"PC2={pca.explained_variance_ratio_[1]:.3f}")

        # Also show variance explained plot
        pca_full = PCA(n_components=min(20, X.shape[1]), random_state=42)
        pca_full.fit(X)
        import plotly.express as px
        var_df = pd.DataFrame({
            "Component": [f"PC{i+1}" for i in range(len(pca_full.explained_variance_ratio_))],
            "Variance Explained": pca_full.explained_variance_ratio_,
            "Cumulative": np.cumsum(pca_full.explained_variance_ratio_),
        })
        fig_var = px.bar(var_df, x="Component", y="Variance Explained",
                         title="PCA Variance Explained", template=PLOTLY_TEMPLATE,
                         color_discrete_sequence=["#8b5cf6"])
        fig_var.add_scatter(x=var_df["Component"], y=var_df["Cumulative"],
                           name="Cumulative", line=dict(color="#f59e0b", width=2))
        st.plotly_chart(fig_var, use_container_width=True)
    else:
        try:
            from umap import UMAP
            reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            embedding = reducer.fit_transform(X)
        except ImportError:
            st.error("Install umap-learn: `pip install umap-learn`")
            st.stop()

    labels = df["disorder_category"].values if "disorder_category" in df.columns else ["Unknown"] * len(df)
    fig = plot_dimensionality_reduction(embedding, labels, method=method)
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown("### Statistical Significance Tests")
    st.markdown("Kruskal-Wallis H-test: non-parametric test for differences across disorder categories.")

    if "disorder_category" not in df.columns:
        st.warning("Labels required for statistical tests.")
    else:
        from scipy.stats import kruskal

        test_feats = [f for f in CLINICAL_FEATURES if f in df.columns][:15]
        results = []
        groups = df["disorder_category"].unique()

        for feat in test_feats:
            group_data = [df[df["disorder_category"] == g][feat].dropna().values for g in groups]
            group_data = [g for g in group_data if len(g) > 1]
            if len(group_data) >= 2:
                try:
                    stat, p_val = kruskal(*group_data)
                    results.append({
                        "Feature": feat,
                        "H-statistic": round(stat, 3),
                        "p-value": f"{p_val:.2e}",
                        "Significant (p<0.05)": "✅" if p_val < 0.05 else "❌",
                    })
                except Exception:
                    pass

        if results:
            results_df = pd.DataFrame(results).sort_values("H-statistic", ascending=False)
            st.dataframe(results_df, use_container_width=True)
        else:
            st.info("No valid tests could be computed.")
