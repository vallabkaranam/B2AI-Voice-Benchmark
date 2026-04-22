# ML4Health Voice Biomarker Dashboard

Multi-disorder voice classification on Bridge2AI-Voice v3.0.0 with SHAP explainability.

## Quick Start

```bash
cd dashboard
pip install -r requirements.txt
streamlit run app.py
```

## Pages

| Page | Description |
|------|-------------|
| 📊 Data Explorer | Browse dataset, view statistics, filter by task/disorder |
| 📈 EDA | Correlations, violin plots, PCA/UMAP projections |
| 🤖 Classification | Train LR/RF/XGBoost/LightGBM/Ensemble, compare results |
| 🎯 Explainability | SHAP: global, per-disorder, per-patient analysis |
| 🔬 Task Analysis | Per-voice-task-type classification performance |
| 🩺 Screening Demo | AriaPitch-style flag system (green/yellow/orange/red) |

## Data Requirements

Place the B2AI dataset at:
```
ML Health/diana-notebooks-dataset/B2AI Dataset/B2AI Dataset/adult/
├── features/static_features.tsv
└── phenotype/
    ├── demographics/demographics.tsv
    └── diagnosis/*.tsv (21 diagnosis files)
```

## Team
Diana Cristea · Abhinav Barat · Fisayo Oke · Vallab Karanam
INFO 5375, Spring 2026
