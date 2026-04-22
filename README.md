# B2AI-Voice-Benchmark: Multi-Disorder Voice Biomarker Classification

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red.svg)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Bridge2AI--Voice-green.svg)](https://physionet.org/content/bridge2ai-voice/3.0.0/)

A comprehensive benchmark study for multi-disorder voice classification using the NIH Bridge2AI-Voice v3.0.0 dataset. This project implements a robust machine learning pipeline to discriminate between Neurological, Mood, Respiratory, and Voice disorders, featuring clinical explainability via SHAP.

## 🚀 Key Features

- **Multi-Disorder Taxonomy**: Programmatic label construction from 21 clinical phenotype files into 5 categories (Voice, Neuro, Mood, Respiratory, Control).
- **Advanced ML Pipeline**: Implementation of XGBoost, Random Forest, LightGBM, and Voting Ensembles with SMOTE for class imbalance.
- **Clinical Explainability**: Multi-level SHAP analysis (Global, Per-Disorder, and Per-Patient) mapped to vocal pathophysiology.
- **Interactive Dashboard**: A full Streamlit application for data exploration, model evaluation, and a real-time screening demo.
- **Academic Benchmark**: The first documented ML benchmark on the v3.0.0 release of the B2AI-Voice cohort.

## 📁 Project Structure

```text
├── ML4Health_Final_Experiments.py  # End-to-end research notebook (Colab compatible)
├── ML4Health_Final_Report.md       # Full academic report (4,000+ words)
├── dashboard/                      # Streamlit Dashboard application
│   ├── app.py                      # Landing page
│   ├── pages/                      # EDA, Classification, Explainability, etc.
│   ├── utils/                      # Data loaders, modeling, and visualization
│   └── requirements.txt
└── .gitignore
```

## 🛠️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/vallabkaranam/B2AI-Voice-Benchmark.git
   cd B2AI-Voice-Benchmark
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r dashboard/requirements.txt
   ```

3. **Data Placement**:
   Place the Bridge2AI-Voice v3.0.0 dataset in a folder named `ML Health` in the root directory:
   ```text
   ML Health/diana-notebooks-dataset/B2AI Dataset/B2AI Dataset/adult/
   ├── features/static_features.tsv
   └── phenotype/diagnosis/*.tsv
   ```

## 📊 Dashboard Usage

Launch the interactive dashboard to explore the data and models:
```bash
streamlit run dashboard/app.py
```

## 🧪 Research Pipeline

The `ML4Health_Final_Experiments.py` script (compatible with Google Colab via `# %%` cells) contains the full research workflow:
1. Label construction from phenotype TSVs.
2. Clinical feature engineering (Jitter, Shimmer, HNR, F0, CPP).
3. Flat vs. Hierarchical model evaluation.
4. SHAP feature attribution and clinical interpretation.

## 👥 Authors
- **Diana Cristea**
- **Abhinav Barat**
- **Fisayo Oke**
- **Vallab Karanam**

*INFO 5375: Machine Learning for Health, Spring 2026*
