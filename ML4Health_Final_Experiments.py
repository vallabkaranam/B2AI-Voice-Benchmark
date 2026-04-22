# %% [markdown]
# # ML4Health Final Experiments — Multi-Disorder Voice Biomarker Classification
# **Bridge2AI-Voice v3.0.0 Benchmark**
#
# Diana Cristea · Abhinav Barat · Fisayo Oke · Vallab Karanam
#
# INFO 5375, Spring 2026

# %% [markdown]
# ## Section 0: Setup & Data Loading

# %%
# Install dependencies (uncomment for Colab)
# !pip install -q scikit-learn xgboost lightgbm imbalanced-learn shap umap-learn plotly seaborn scipy

import pandas as pd
import numpy as np
import os, glob, warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report, confusion_matrix, roc_curve, auc)
from sklearn.decomposition import PCA

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import shap

print("✅ All packages imported successfully")

# %%
# --- Mount Google Drive (Colab) ---
# from google.colab import drive
# drive.mount('/content/drive')
# BASE = '/content/drive/MyDrive/ML4HealthFinal'

# --- Local paths ---
BASE = '/Users/vallabkaranam/Desktop/ML4HealthFinal'
DATA = os.path.join(BASE, 'ML Health', 'diana-notebooks-dataset', 'B2AI Dataset', 'B2AI Dataset', 'adult')
FEATURES_PATH = os.path.join(DATA, 'features', 'static_features.tsv')
DIAGNOSIS_DIR = os.path.join(DATA, 'phenotype', 'diagnosis')
DEMOGRAPHICS_PATH = os.path.join(DATA, 'phenotype', 'demographics', 'demographics.tsv')

# %%
# Load static features
raw_df = pd.read_csv(FEATURES_PATH, sep='\t')
print(f"Static features shape: {raw_df.shape}")
print(f"Unique participants: {raw_df['participant_id'].nunique()}")
print(f"Columns: {list(raw_df.columns[:10])}...")

# %%
# --- BUILD DISORDER LABELS FROM PHENOTYPE DIAGNOSIS FILES ---
DIAGNOSIS_TO_CATEGORY = {
    "laryngitis": "Voice", "benign_lesions": "Voice", "muscle_tension_dysphonia": "Voice",
    "laryngeal_dystonia": "Voice", "laryngeal_cancer": "Voice", "precancerous_lesions": "Voice",
    "glottic_insufficiency": "Voice", "unilateral_vocal_fold_paralysis": "Voice", "airway_stenosis": "Voice",
    "parkinsons_disease": "Neurological", "amyotrophic_lateral_sclerosis": "Neurological",
    "cognitive_impairment": "Neurological",
    "depression": "Mood", "anxiety": "Mood", "bipolar_disorder": "Mood",
    "ptsd_adult": "Mood", "adhd_adult": "Mood",
    "copd_and_asthma": "Respiratory", "unexplained_chronic_cough": "Respiratory",
    "control": "Control",
}

records = []
for tsv_path in glob.glob(os.path.join(DIAGNOSIS_DIR, '*.tsv')):
    name = os.path.splitext(os.path.basename(tsv_path))[0]
    cat = DIAGNOSIS_TO_CATEGORY.get(name)
    if cat is None:
        continue
    diag_df = pd.read_csv(tsv_path, sep='\t')
    if 'participant_id' not in diag_df.columns:
        continue
    for pid in diag_df['participant_id'].unique():
        records.append({'participant_id': str(pid), 'diagnosis': name, 'disorder_category': cat})

labels_df = pd.DataFrame(records)
# Resolve duplicates: keep highest-priority category per participant
priority = {"Control": 0, "Mood": 2, "Respiratory": 3, "Neurological": 4, "Voice": 5}
labels_df['priority'] = labels_df['disorder_category'].map(priority)
labels_df = labels_df.sort_values('priority', ascending=False).drop_duplicates('participant_id', keep='first')
labels_df = labels_df.drop(columns=['priority'])

print(f"\n✅ Labels built from {len(glob.glob(os.path.join(DIAGNOSIS_DIR, '*.tsv')))} diagnosis files")
print(f"Labeled participants: {len(labels_df)}")
print(f"\nDisorder category distribution:")
print(labels_df['disorder_category'].value_counts())

# %%
# --- MERGE FEATURES + LABELS (participant-level aggregation) ---
META_COLS = ['participant_id', 'session_id', 'task_name', 'transcription']
feat_cols = [c for c in raw_df.columns if c not in META_COLS]
numeric_cols = raw_df[feat_cols].select_dtypes(include=[np.number]).columns.tolist()

raw_df['participant_id'] = raw_df['participant_id'].astype(str)
labels_df['participant_id'] = labels_df['participant_id'].astype(str)

# Aggregate: mean features per participant (prevents data leakage)
agg_df = raw_df.groupby('participant_id')[numeric_cols].mean().reset_index()
df = agg_df.merge(labels_df[['participant_id', 'disorder_category', 'diagnosis']], on='participant_id', how='inner')

print(f"\n✅ Merged dataset: {df.shape[0]} participants × {df.shape[1]} columns")
print(f"Class distribution:\n{df['disorder_category'].value_counts()}")

# %% [markdown]
# ## Section 1: Data Exploration

# %%
# Class distribution
fig = px.bar(df['disorder_category'].value_counts().reset_index(),
             x='disorder_category', y='count', color='disorder_category',
             color_discrete_map={"Voice":"#8b5cf6","Neurological":"#3b82f6",
                                 "Mood":"#f59e0b","Respiratory":"#10b981","Control":"#6b7280"},
             title='Disorder Category Distribution (Participant-Level)')
fig.update_layout(showlegend=False, xaxis_title='', yaxis_title='Participants')
fig.show()

# %%
# Per-diagnosis breakdown
diag_counts = df['diagnosis'].value_counts().reset_index()
diag_counts.columns = ['Diagnosis', 'Count']
print("Per-diagnosis breakdown:")
print(diag_counts.to_string())

# %%
# Task type distribution (raw recording-level)
if 'task_name' in raw_df.columns:
    task_counts = raw_df['task_name'].value_counts().head(20).reset_index()
    task_counts.columns = ['Task', 'Count']
    fig = px.bar(task_counts, x='Task', y='Count', title='Top 20 Task Types (Recording-Level)',
                 color_discrete_sequence=['#8b5cf6'])
    fig.update_layout(xaxis_tickangle=-45)
    fig.show()
    print(f"Total task types: {raw_df['task_name'].nunique()}")

# %%
# Recording counts per participant
recs_per_participant = raw_df.groupby('participant_id').size()
print(f"Recordings per participant — mean: {recs_per_participant.mean():.1f}, "
      f"median: {recs_per_participant.median():.0f}, min: {recs_per_participant.min()}, max: {recs_per_participant.max()}")
fig = px.histogram(recs_per_participant.reset_index(name='count'), x='count',
                   title='Distribution of Recordings per Participant',
                   labels={'count': 'Number of Recordings'}, color_discrete_sequence=['#667eea'])
fig.show()

# %%
# Demographics (if available)
try:
    demo_df = pd.read_csv(DEMOGRAPHICS_PATH, sep='\t')
    print(f"Demographics loaded: {demo_df.shape}")
    if 'sex_at_birth' in demo_df.columns:
        print(f"\nSex distribution:\n{demo_df['sex_at_birth'].value_counts()}")
    if 'edu_level' in demo_df.columns:
        print(f"\nEducation levels:\n{demo_df['edu_level'].value_counts().head(5)}")
except Exception as e:
    print(f"Demographics not loaded: {e}")

# %%
# Missing values
null_pct = df[numeric_cols].isnull().sum() / len(df) * 100
high_null = null_pct[null_pct > 5].sort_values(ascending=False)
print(f"Features with >5% missing: {len(high_null)}")
if len(high_null) > 0:
    print(high_null.head(10))

# %% [markdown]
# ## Section 2: Feature Engineering & Preprocessing

# %%
# Clinical features (prioritized per TA feedback: clinical interpretability first)
CLINICAL_FEATURES = [
    "jitterLocal_sma3nz_amean", "local_jitter", "rap_jitter", "ppq5_jitter",
    "shimmerLocaldB_sma3nz_amean", "local_shimmer", "localDB_shimmer", "apq3_shimmer", "apq5_shimmer",
    "HNRdBACF_sma3nz_amean", "mean_hnr_db",
    "F0semitoneFrom27.5Hz_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2", "mean_f0_hertz", "std_f0_hertz",
    "cepstral_peak_prominence_mean",
    "F1frequency_sma3nz_amean", "F2frequency_sma3nz_amean", "F3frequency_sma3nz_amean",
    "loudness_sma3_amean", "mean_intensity_db",
    "spectral_slope", "spectral_tilt", "spectral_gravity",
    "mfcc1_sma3_amean", "mfcc2_sma3_amean", "mfcc3_sma3_amean", "mfcc4_sma3_amean",
    "speaking_rate", "articulation_rate", "phonation_ratio",
    "stoi", "pesq", "si_sdr",
]
clinical_available = [f for f in CLINICAL_FEATURES if f in df.columns]
print(f"Clinical features available: {len(clinical_available)} / {len(CLINICAL_FEATURES)}")

# %%
# Prepare X, y
X_all = df[numeric_cols].values
X_clinical = df[clinical_available].values
y = df['disorder_category'].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)
class_names = le.classes_
print(f"Classes: {list(class_names)}")
print(f"All features X shape: {X_all.shape}")
print(f"Clinical features X shape: {X_clinical.shape}")

# %% [markdown]
# ## Section 3: Exploratory Data Analysis

# %%
# Correlation heatmap (clinical features)
plt.figure(figsize=(14, 11))
corr = df[clinical_available].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0, annot=False, fmt='.2f',
            square=True, linewidths=0.5, vmin=-1, vmax=1)
plt.title('Clinical Feature Correlation Matrix', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'fig_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# Violin plots: key features by disorder
key_feats = ['mean_f0_hertz', 'local_jitter', 'local_shimmer', 'mean_hnr_db',
             'cepstral_peak_prominence_mean', 'mfcc1_sma3_amean']
key_feats = [f for f in key_feats if f in df.columns]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for i, feat in enumerate(key_feats[:6]):
    ax = axes[i // 3, i % 3]
    order = ['Control', 'Voice', 'Neurological', 'Mood', 'Respiratory']
    order = [o for o in order if o in df['disorder_category'].unique()]
    sns.violinplot(data=df, x='disorder_category', y=feat, order=order, ax=ax,
                   palette={"Voice":"#8b5cf6","Neurological":"#3b82f6","Mood":"#f59e0b",
                            "Respiratory":"#10b981","Control":"#6b7280"})
    ax.set_title(feat, fontsize=10)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=30)
plt.suptitle('Acoustic Feature Distributions by Disorder Category', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'fig_features_by_disorder.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# PCA
pca = PCA(n_components=2, random_state=42)
imputer = SimpleImputer(strategy='mean')
scaler = StandardScaler()
X_pca = pca.fit_transform(scaler.fit_transform(imputer.fit_transform(X_all)))

pca_df = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'Category': y})
fig = px.scatter(pca_df, x='PC1', y='PC2', color='Category',
                 color_discrete_map={"Voice":"#8b5cf6","Neurological":"#3b82f6",
                                     "Mood":"#f59e0b","Respiratory":"#10b981","Control":"#6b7280"},
                 title=f'PCA Projection (Var explained: {pca.explained_variance_ratio_.sum():.3f})',
                 opacity=0.7)
fig.show()

# %%
# UMAP
try:
    from umap import UMAP
    reducer = UMAP(n_components=2, random_state=42, n_neighbors=15)
    X_umap = reducer.fit_transform(scaler.fit_transform(imputer.fit_transform(X_all)))
    umap_df = pd.DataFrame({'UMAP1': X_umap[:, 0], 'UMAP2': X_umap[:, 1], 'Category': y})
    fig = px.scatter(umap_df, x='UMAP1', y='UMAP2', color='Category',
                     color_discrete_map={"Voice":"#8b5cf6","Neurological":"#3b82f6",
                                         "Mood":"#f59e0b","Respiratory":"#10b981","Control":"#6b7280"},
                     title='UMAP Projection by Disorder Category', opacity=0.7)
    fig.show()
except ImportError:
    print("Install umap-learn for UMAP visualization")

# %%
# Kruskal-Wallis tests
from scipy.stats import kruskal

kw_results = []
groups = df['disorder_category'].unique()
for feat in clinical_available:
    group_data = [df[df['disorder_category'] == g][feat].dropna().values for g in groups]
    group_data = [g for g in group_data if len(g) > 1]
    if len(group_data) >= 2:
        try:
            stat, p = kruskal(*group_data)
            kw_results.append({'Feature': feat, 'H-stat': round(stat, 3), 'p-value': p,
                               'Significant': '✅' if p < 0.05 else '❌'})
        except:
            pass

kw_df = pd.DataFrame(kw_results).sort_values('H-stat', ascending=False)
print("Kruskal-Wallis Test Results (top 15):")
print(kw_df.head(15).to_string())
# %% [markdown]
# ## Section 4: Classification — Flat 5-Class

# %%
def build_pipeline(clf, use_smote=True):
    steps = [('imputer', SimpleImputer(strategy='mean')), ('scaler', StandardScaler())]
    if use_smote:
        steps.append(('smote', SMOTE(random_state=42)))
    steps.append(('clf', clf))
    return ImbPipeline(steps)

def evaluate_model(name, clf, X, y_enc, class_names, test_size=0.2, use_smote=True):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=test_size, random_state=42, stratify=y_enc)
    pipe = build_pipeline(clf, use_smote)
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    y_prob = pipe.predict_proba(X_te) if hasattr(pipe, 'predict_proba') else None
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_te, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_te, y_pred, average='macro', zero_division=0)
    auc_val = None
    if y_prob is not None:
        try: auc_val = roc_auc_score(y_te, y_prob, multi_class='ovr', average='macro')
        except: pass
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring='f1_macro')
    return {'name': name, 'pipe': pipe, 'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1,
            'auc': auc_val, 'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
            'y_te': y_te, 'y_pred': y_pred, 'y_prob': y_prob, 'X_te': X_te, 'classes': class_names}

# %%
models = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42, multi_class='multinomial'),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=None, class_weight='balanced', random_state=42),
    'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=8, random_state=42, eval_metric='mlogloss', verbosity=0, use_label_encoder=False),
    'LightGBM': LGBMClassifier(n_estimators=200, learning_rate=0.1, class_weight='balanced', random_state=42, verbosity=-1),
    'Voting Ensemble': VotingClassifier(estimators=[
        ('svm', SVC(C=10, gamma='scale', probability=True, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=8, random_state=42, eval_metric='mlogloss', verbosity=0, use_label_encoder=False)),
    ], voting='soft'),
}

print("Training all models on ALL features...")
results_all = {}
for name, clf in models.items():
    print(f"  Training {name}...", end=' ')
    r = evaluate_model(name, clf, X_all, y_encoded, class_names)
    results_all[name] = r
    print(f"F1={r['f1']:.4f}, Acc={r['acc']:.4f}, AUC={r['auc']:.4f}" if r['auc'] else f"F1={r['f1']:.4f}")

# %%
# Results table
rows = []
for name, r in results_all.items():
    rows.append({'Model': name, 'Accuracy': f"{r['acc']:.4f}", 'Precision': f"{r['prec']:.4f}",
                 'Recall': f"{r['rec']:.4f}", 'F1 (macro)': f"{r['f1']:.4f}",
                 'AUC-ROC': f"{r['auc']:.4f}" if r['auc'] else 'N/A',
                 'CV F1': f"{r['cv_mean']:.4f}±{r['cv_std']:.4f}"})
results_table = pd.DataFrame(rows)
print("\n📊 Model Comparison — Flat 5-Class (All Features)")
print(results_table.to_string(index=False))

best_name = max(results_all, key=lambda k: results_all[k]['f1'])
print(f"\n🏆 Best model: {best_name} (F1={results_all[best_name]['f1']:.4f})")

# %%
# Clinical features only (ablation per TA feedback)
print("\nTraining on CLINICAL features only (ablation)...")
results_clinical = {}
for name, clf_factory in [('LR', lambda: LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42, multi_class='multinomial')),
                           ('RF', lambda: RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)),
                           ('XGBoost', lambda: XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=8, random_state=42, eval_metric='mlogloss', verbosity=0, use_label_encoder=False))]:
    r = evaluate_model(name, clf_factory(), X_clinical, y_encoded, class_names)
    results_clinical[name] = r
    print(f"  {name}: F1={r['f1']:.4f}")

# %%
# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, name in enumerate(['Random Forest', 'XGBoost', 'Voting Ensemble']):
    if name not in results_all: continue
    r = results_all[name]
    cm = confusion_matrix(r['y_te'], r['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=class_names,
                yticklabels=class_names, ax=axes[i])
    axes[i].set_title(f'{name}\nF1={r["f1"]:.4f}', fontsize=11)
    axes[i].set_xlabel('Predicted'); axes[i].set_ylabel('Actual')
plt.suptitle('Confusion Matrices — 5-Class Classification', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'fig_confusion_matrices.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# ROC curves
from sklearn.preprocessing import label_binarize
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#8b5cf6', '#3b82f6', '#f59e0b', '#10b981', '#ef4444']
for i, (name, r) in enumerate(results_all.items()):
    if r['y_prob'] is None: continue
    y_bin = label_binarize(r['y_te'], classes=list(range(len(class_names))))
    fpr_list, tpr_list = [], []
    for c in range(len(class_names)):
        fpr, tpr, _ = roc_curve(y_bin[:, c], r['y_prob'][:, c])
        fpr_list.append(fpr); tpr_list.append(tpr)
    all_fpr = np.unique(np.concatenate(fpr_list))
    mean_tpr = np.zeros_like(all_fpr)
    for fpr, tpr in zip(fpr_list, tpr_list):
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= len(class_names)
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, label=f'{name} (AUC={macro_auc:.3f})', color=colors[i % len(colors)], linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title('ROC Curves (Macro-Average)')
ax.legend(loc='lower right', fontsize=9); plt.tight_layout()
plt.savefig(os.path.join(BASE, 'fig_roc_curves.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## Section 5: Hierarchical Classification

# %%
y_binary = np.where(y == 'Control', 'Control', 'Disorder')
le_bin = LabelEncoder()
y_bin_enc = le_bin.fit_transform(y_binary)

print("=== Level 1: Disorder vs Control ===")
r_l1 = evaluate_model('XGBoost L1', XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=8,
    random_state=42, eval_metric='logloss', verbosity=0, use_label_encoder=False),
    X_all, y_bin_enc, le_bin.classes_)
print(f"L1 F1={r_l1['f1']:.4f}, Acc={r_l1['acc']:.4f}")
print(classification_report(r_l1['y_te'], r_l1['y_pred'], target_names=le_bin.classes_))

disorder_mask = y != 'Control'
X_dis = X_all[disorder_mask]
y_dis = y[disorder_mask]
le_dis = LabelEncoder()
y_dis_enc = le_dis.fit_transform(y_dis)

print("=== Level 2: 4-Class Among Disorders ===")
r_l2 = evaluate_model('XGBoost L2', XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=8,
    random_state=42, eval_metric='mlogloss', verbosity=0, use_label_encoder=False),
    X_dis, y_dis_enc, le_dis.classes_)
print(f"L2 F1={r_l2['f1']:.4f}, Acc={r_l2['acc']:.4f}")
print(classification_report(r_l2['y_te'], r_l2['y_pred'], target_names=le_dis.classes_))

# Compare
flat_f1 = results_all['XGBoost']['f1']
print(f"\n📊 Comparison: Flat 5-class F1={flat_f1:.4f} vs Hierarchical L1={r_l1['f1']:.4f} + L2={r_l2['f1']:.4f}")

# %% [markdown]
# ## Section 6: Model Evaluation Summary

# %%
print("\n" + "="*70)
print("FINAL MODEL COMPARISON TABLE")
print("="*70)
print(results_table.to_string(index=False))
print(f"\n🏆 Best flat model: {best_name} (F1={results_all[best_name]['f1']:.4f})")
print(f"📊 Hierarchical: L1 F1={r_l1['f1']:.4f}, L2 F1={r_l2['f1']:.4f}")

# %%
# UCI PD Baseline Comparison
print("\n--- UCI PD Baseline Comparison ---")
print("UCI XGBoost: F1=0.966, AUC-ROC=0.969 (binary PD vs Healthy, 195 recordings)")
print(f"B2AI {best_name}: F1={results_all[best_name]['f1']:.4f}, AUC={results_all[best_name]['auc']:.4f}" if results_all[best_name]['auc'] else f"B2AI {best_name}: F1={results_all[best_name]['f1']:.4f}")
print("Note: UCI is binary (2-class), B2AI is 5-class — lower F1 expected for harder multi-class task.")

# %%
# Precision-Recall curves
from sklearn.metrics import precision_recall_curve, average_precision_score
fig, ax = plt.subplots(figsize=(8, 6))
colors_pr = ['#8b5cf6', '#3b82f6', '#f59e0b', '#10b981', '#ef4444']
for i, (name, r) in enumerate(results_all.items()):
    if r['y_prob'] is None: continue
    y_bin = label_binarize(r['y_te'], classes=list(range(len(class_names))))
    for c in range(len(class_names)):
        prec_c, rec_c, _ = precision_recall_curve(y_bin[:, c], r['y_prob'][:, c])
        if c == 0:  # Only plot macro-average per model
            ap = average_precision_score(y_bin, r['y_prob'], average='macro')
            # Compute macro PR curve
            all_rec = np.linspace(0, 1, 100)
            mean_prec = np.zeros_like(all_rec)
            for cc in range(len(class_names)):
                p_cc, r_cc, _ = precision_recall_curve(y_bin[:, cc], r['y_prob'][:, cc])
                mean_prec += np.interp(all_rec, r_cc[::-1], p_cc[::-1])
            mean_prec /= len(class_names)
            ax.plot(all_rec, mean_prec, label=f'{name} (AP={ap:.3f})', color=colors_pr[i % len(colors_pr)], linewidth=2)
            break
ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_title('Precision-Recall Curves (Macro-Average)')
ax.legend(loc='lower left', fontsize=9); plt.tight_layout()
plt.savefig(os.path.join(BASE, 'fig_pr_curves.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## Section 7: SHAP Explainability (Core Deliverable)
#
# **Clinical Interpretation Guide**:
# - **Jitter** (local, rap, ppq5): Measures cycle-to-cycle pitch variation. Elevated in PD (vocal fold rigidity) and voice disorders (structural lesions).
# - **Shimmer** (local, localDB, apq): Amplitude perturbation. Elevated in respiratory conditions (airflow irregularity) and voice disorders.
# - **HNR**: Harmonics-to-noise ratio. Lower = more noise in voice. Reduced across all pathologies.
# - **F0 / Pitch variability**: Reduced in PD (monotone speech) AND depression (flat affect) — a key overlap.
# - **CPP**: Cepstral peak prominence. Reduced in breathy/rough voices (laryngeal pathology).
# - **Loudness**: Reduced in PD (hypophonia). May be elevated in some mood conditions.
# - **Speaking rate**: Slowed in neurological conditions (bradykinesia).
# - **Formants (F1-F3)**: Vocal tract resonances. Altered by structural changes in voice disorders.

# %%
# Use best model for SHAP
best_result = results_all[best_name]
best_pipe = best_result['pipe']
clf_shap = best_pipe.named_steps['clf']
imp = best_pipe.named_steps['imputer']
sc = best_pipe.named_steps['scaler']

X_transformed = sc.transform(imp.transform(X_all))
# Subsample for SHAP speed
np.random.seed(42)
shap_idx = np.random.choice(len(X_transformed), min(200, len(X_transformed)), replace=False)
X_shap = X_transformed[shap_idx]

print(f"Computing SHAP values for {best_name} ({len(X_shap)} samples)...")
try:
    explainer = shap.TreeExplainer(clf_shap)
    shap_values = explainer.shap_values(X_shap)
    print(f"✅ SHAP computed. Shape: {[sv.shape for sv in shap_values] if isinstance(shap_values, list) else shap_values.shape}")
except Exception as e:
    print(f"TreeExplainer failed ({e}), falling back to KernelExplainer...")
    explainer = shap.KernelExplainer(clf_shap.predict_proba, X_shap[:50])
    shap_values = explainer.shap_values(X_shap)

# %%
# Global SHAP bar plot
if isinstance(shap_values, list):
    mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
else:
    mean_abs = np.abs(shap_values).mean(axis=(0, 2)) if len(shap_values.shape) == 3 else np.abs(shap_values).mean(axis=0)

top_n = 20
top_idx = np.argsort(mean_abs)[-top_n:]
plt.figure(figsize=(10, 8))
plt.barh(range(top_n), mean_abs[top_idx], color='#8b5cf6')
plt.yticks(range(top_n), [numeric_cols[i] if i < len(numeric_cols) else f'feat_{i}' for i in top_idx])
plt.xlabel('Mean |SHAP value|'); plt.title(f'Global Feature Importance — {best_name}')
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'fig_shap_global.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# Beeswarm plot (class 0)
plt.figure(figsize=(10, 8))
sv_plot = shap_values[0] if isinstance(shap_values, list) else shap_values
shap.summary_plot(sv_plot, X_shap, feature_names=numeric_cols[:X_shap.shape[1]],
                  plot_type='dot', show=False, max_display=20)
plt.title(f'SHAP Beeswarm — {best_name}')
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'fig_shap_beeswarm.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# Per-disorder SHAP
if isinstance(shap_values, list) and len(shap_values) == len(class_names):
    fig, axes = plt.subplots(1, len(class_names), figsize=(5 * len(class_names), 6))
    for c_idx, c_name in enumerate(class_names):
        sv = shap_values[c_idx]
        top = np.argsort(np.abs(sv).mean(axis=0))[-8:]
        feat_names = [numeric_cols[i] if i < len(numeric_cols) else f'f{i}' for i in top]
        vals = np.abs(sv[:, top]).mean(axis=0)
        axes[c_idx].barh(range(len(top)), vals, color=['#8b5cf6','#3b82f6','#f59e0b','#10b981','#6b7280'][c_idx % 5])
        axes[c_idx].set_yticks(range(len(top))); axes[c_idx].set_yticklabels(feat_names, fontsize=8)
        axes[c_idx].set_title(c_name, fontsize=11)
    plt.suptitle('Per-Disorder SHAP Feature Importance', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'fig_shap_per_disorder.png'), dpi=150, bbox_inches='tight')
    plt.show()

# %%
# Waterfall plots (3 examples)
for sample_i in [0, 10, 25]:
    if sample_i >= len(X_shap): break
    sv_sample = shap_values[0][sample_i] if isinstance(shap_values, list) else shap_values[sample_i]
    exp = shap.Explanation(values=sv_sample[:len(numeric_cols)], base_values=0,
                           data=X_shap[sample_i, :len(numeric_cols)],
                           feature_names=numeric_cols[:len(sv_sample)])
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp, show=False, max_display=12)
    plt.title(f'Patient {shap_idx[sample_i]} — Individual Explanation')
    plt.tight_layout(); plt.show()

# %%
# Feature ablation: remove top-5 SHAP features
top5_idx = np.argsort(mean_abs)[-5:]
top5_names = [numeric_cols[i] for i in top5_idx if i < len(numeric_cols)]
print(f"Top 5 SHAP features: {top5_names}")

ablated_cols = [c for c in numeric_cols if c not in top5_names]
X_ablated = df[ablated_cols].values
r_ablated = evaluate_model('XGBoost (ablated)', XGBClassifier(n_estimators=200, learning_rate=0.1,
    max_depth=8, random_state=42, eval_metric='mlogloss', verbosity=0, use_label_encoder=False),
    X_ablated, y_encoded, class_names)
print(f"Full model F1:    {results_all['XGBoost']['f1']:.4f}")
print(f"Ablated model F1: {r_ablated['f1']:.4f}")
print(f"Performance drop:  {results_all['XGBoost']['f1'] - r_ablated['f1']:.4f}")

# %% [markdown]
# ## Section 8: Per-Task-Type Analysis

# %%
raw_labeled = raw_df.merge(labels_df[['participant_id', 'disorder_category']], on='participant_id', how='inner')
task_counts = raw_labeled['task_name'].value_counts()
top_tasks = task_counts[task_counts >= 100].index.tolist()[:8]

print("Per-task classification (XGBoost):")
task_results = []
for task in top_tasks:
    task_df = raw_labeled[raw_labeled['task_name'] == task]
    if task_df['disorder_category'].nunique() < 2: continue
    X_t = task_df[numeric_cols].values
    le_t = LabelEncoder(); y_t = le_t.fit_transform(task_df['disorder_category'].values)
    try:
        r = evaluate_model(task, XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
            random_state=42, eval_metric='mlogloss', verbosity=0, use_label_encoder=False),
            X_t, y_t, le_t.classes_)
        task_results.append({'Task': task, 'N': len(task_df), 'Classes': task_df['disorder_category'].nunique(),
                             'F1': r['f1'], 'Acc': r['acc']})
        print(f"  {task}: N={len(task_df)}, F1={r['f1']:.4f}")
    except Exception as e:
        print(f"  {task}: FAILED ({e})")

if task_results:
    task_df_results = pd.DataFrame(task_results).sort_values('F1', ascending=False)
    print(f"\n🏆 Best task: {task_df_results.iloc[0]['Task']} (F1={task_df_results.iloc[0]['F1']:.4f})")

# %% [markdown]
# ## Section 9: Results Summary & Export

# %%
import joblib
best_pipe_final = results_all[best_name]['pipe']
save_path = os.path.join(BASE, 'best_model.joblib')
joblib.dump({'pipeline': best_pipe_final, 'label_encoder': le, 'class_names': list(class_names),
             'feature_columns': numeric_cols}, save_path)
print(f"✅ Best model saved: {save_path}")

# %%
print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)
print(f"\nDataset: Bridge2AI-Voice v3.0.0")
print(f"Participants: {len(df)} labeled, {raw_df['participant_id'].nunique()} total")
print(f"Features: {len(numeric_cols)} (all), {len(clinical_available)} (clinical)")
print(f"Classes: {list(class_names)}")
print(f"\n--- Flat 5-Class Results ---")
print(results_table.to_string(index=False))
print(f"\n--- Hierarchical Results ---")
print(f"Level 1 (Disorder vs Control): F1={r_l1['f1']:.4f}")
print(f"Level 2 (4-class disorders):   F1={r_l2['f1']:.4f}")
print(f"\n--- Best Model: {best_name} ---")
print(f"F1 (macro): {results_all[best_name]['f1']:.4f}")
print(f"AUC-ROC:    {results_all[best_name]['auc']:.4f}" if results_all[best_name]['auc'] else "")
print(f"\n--- SHAP Top Features ---")
for i in np.argsort(mean_abs)[-10:][::-1]:
    if i < len(numeric_cols):
        print(f"  {numeric_cols[i]}: {mean_abs[i]:.6f}")
print(f"\n--- Feature Ablation ---")
print(f"Full: F1={results_all['XGBoost']['f1']:.4f} → Ablated (top-5 removed): F1={r_ablated['f1']:.4f}")
print(f"\n--- Figures saved to {BASE} ---")
print("  fig_correlation_heatmap.png, fig_features_by_disorder.png")
print("  fig_confusion_matrices.png, fig_roc_curves.png")
print("  fig_shap_global.png, fig_shap_beeswarm.png, fig_shap_per_disorder.png")
print("\n✅ ALL EXPERIMENTS COMPLETE")
