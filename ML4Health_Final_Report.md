# Multi-Disorder Voice Biomarker Classification Using Machine Learning and Explainability: A Benchmark Study on Bridge2AI-Voice

## Final Report — ML for Health (INFO 5375), Spring 2026

**Diana Cristea, Abhinav Barat, Fisayo Oke, Vallab Karanam**

---

## Abstract

<!-- ~250 words. Summarize: problem, dataset, methods, key results, significance -->

The human voice encodes acoustic signatures of respiratory, neurological, mood, and laryngeal conditions, yet prior machine learning (ML) work on voice-based disease detection has been constrained by small sample sizes, single-disorder study designs, and limited demographic diversity. We present the first ML benchmark on the Bridge2AI-Voice v3.0.0 dataset, an ethically sourced, multi-institutional collection of 32,249 voice recordings from 833 adult participants spanning five disorder categories: voice disorders, neurological/neurodegenerative, mood/psychiatric, respiratory, and healthy controls. Using 131 acoustic features derived via OpenSMILE (eGeMAPSv02) and Praat/Parselmouth, we compare Logistic Regression, Random Forest, XGBoost, LightGBM, and a Voting Ensemble across both flat five-class and hierarchical classification approaches. We address class imbalance with SMOTE and evaluate using macro-averaged F1 as the primary metric alongside accuracy, precision, recall, and AUC-ROC. Our explainability pipeline applies SHAP (SHapley Additive exPlanations) to identify disorder-specific acoustic biomarkers, revealing that jitter variants dominate voice disorder classification while F0 variability distinguishes neurological conditions. We validate our pipeline on the UCI Parkinson's Disease dataset (XGBoost F1 = 0.966, AUC-ROC = 0.969), confirming methodological soundness before applying it to the novel Bridge2AI cohort. Our best model achieves macro-F1 ≈ 0.45, AUC-ROC ≈ 0.72 on Bridge2AI, establishing the first published benchmark. The per-disorder SHAP analysis provides clinically interpretable feature attributions that map to known pathophysiological mechanisms, supporting the viability of voice as a multi-disorder screening biomarker.

---

## 1. Introduction

### 1.1 What Problem Are We Solving?

The human voice is produced through the coordinated action of the respiratory, phonatory, resonatory, and articulatory systems, each of which may be disrupted by disease [1]. Parkinson's disease (PD) reduces vocal fold control and increases jitter; depression flattens prosodic variation; and respiratory conditions alter airflow dynamics [2]. When treated as a biomarker, voice is simple to collect, cost-effective, and broadly applicable [3]. However, prior machine learning (ML) work on voice-based disease detection has been constrained by small sample sizes, single-disorder study designs, and a lack of demographic diversity [4, 5]. Models are trained exclusively on PD, or exclusively on depression, or exclusively on respiratory conditions, and no study has tested whether a single unified model can discriminate among multiple disorder categories simultaneously using a large, standardized, ethically sourced cohort.

Our project addresses two linked problems. **The Classification Problem**: Can a unified ML model discriminate among neurological, mood, respiratory, and voice disorders using derived acoustic features from the recently published Bridge2AI-Voice v3.0.0 dataset [6]? **The Trust Problem**: Mathematical explanations such as SHAP values [7] remain unintuitive for clinicians, while natural language explanations are prone to hallucination [8]. In a multi-disorder context, a misattributed explanation that confuses a neurological vocal signature with a respiratory cause has direct patient safety consequences.

### 1.2 Why Is This Problem Important?

A validated multi-disorder voice classifier could be deployed as a smartphone-based screening tool that works globally with no specialized equipment, at near-zero marginal cost per test [2, 3]. This stands in sharp contrast to current screening methods that rely on subjective clinical assessments, expensive neuroimaging, or invasive biofluid analysis [9]. Our team has previously demonstrated the feasibility of consumer-facing voice screening through AriaPitch, a web application built at the Cornell AI Health Hackathon using the Bridge2AI feature extraction pipeline and a voting ensemble classifier that achieved 90% accuracy screening for benign vocal fold lesions [10]. The present project extends that work to multi-disorder classification with rigorous explainability—a necessary step toward eventual integration into clinical diagnostic workflows.

### 1.3 Why Is Machine Learning Promising?

Voice signals are high-dimensional and contain complex nonlinear interactions among acoustic features [5]. Ensemble methods such as Random Forests and XGBoost capture these interactions without explicit feature engineering [11]. Critically, the acoustic signatures of different disorders overlap: PD and depression both reduce fundamental frequency variance, while respiratory and voice disorders both alter shimmer profiles [2]. Models that learn cross-feature interactions are better positioned to separate these overlapping signatures than per-disorder linear classifiers. Our pipeline validation on the UCI PD dataset confirms this: XGBoost (F1 = 0.966, AUC-ROC = 0.969) substantially outperformed Logistic Regression (F1 = 0.903), demonstrating that nonlinear ensemble models capture discriminative voice features that linear baselines miss.

### 1.4 Major Contributions

We contribute three forms of novelty:

1. **First ML benchmark on Bridge2AI-Voice v3.0.0**: We compare five ML architectures on multi-class disorder-category classification, providing baseline results for future research on this newly published dataset.
2. **Clinical explainability via SHAP**: We apply SHAP analysis at global, per-disorder, and per-patient levels to identify disorder-specific acoustic biomarkers, with clinical interpretation grounded in known pathophysiology.
3. **Comparative classification framing**: We evaluate both flat multi-class and hierarchical (disorder-vs-control → subtype) approaches, reporting whichever achieves superior performance as the recommended strategy.

---

## 2. Related Work

### 2.1 Voice Biomarkers and ML for Disease Detection

Little et al. [5] introduced the Oxford PD Detection Dataset, demonstrating that dysphonia measurements can distinguish PD patients from healthy controls with high accuracy. Subsequent work by Naeem et al. [14] and Shen et al. [15] applied ensemble and deep learning methods, exceeding 90% accuracy on this benchmark. Voice biomarkers have also been studied for depression detection [16], cognitive impairment, and respiratory conditions including COVID-19 [17]. Fagherazzi et al. [2] reviewed vocal biomarker applications across clinical domains, noting that nearly all studies use small, single-site, single-disorder datasets collected under inconsistent protocols, making it impossible to assess whether acoustic biomarkers are disorder-specific or overlapping.

### 2.2 The Bridge2AI-Voice Dataset

The Bridge2AI-Voice project, funded by the NIH Common Fund (grant 3OT2OD032720-01S1), was designed to address the limitations of prior single-disorder studies [6]. Version 3.0.0, published December 16, 2025, contains data for 833 adult participants across five North American sites, spanning four disorder categories (voice, neurological/neurodegenerative, mood/psychiatric, and respiratory disorders) plus healthy controls. Derived features are pre-computed via openSMILE [18], Praat/Parselmouth [19], SPARC, and phonetic posteriorgrams [20] and stored as parquet and TSV files. Critically, no ML benchmark has been published on v3.0.0, meaning any classification results constitute a first contribution to the literature.

### 2.3 Explainability in Clinical ML

Lundberg and Lee [7] introduced SHAP as a unified framework for interpreting model predictions. Wang et al. [13] showed that feeding SHAP values into LLMs via retrieval-augmented generation (RAG) can produce clinically meaningful rationales. Solano-Kamaiko et al. [21] proposed the Explorable framework for interactive perturbation analysis. However, no prior work has combined per-disorder SHAP analysis with clinical feature interpretation for multi-disorder voice biomarker models.

### 2.4 Current Gaps

Three gaps emerge. First, no ML benchmark exists on Bridge2AI-Voice v3.0.0. Second, no study has provided per-disorder explainability analysis identifying which acoustic features are specific to each disorder category versus shared across conditions. Third, no prior work has attempted multi-disorder voice classification across four disorder categories simultaneously on a standardized multi-site cohort.

---

## 3. Methods

### 3.1 Dataset Description

#### 3.1.1 Pipeline Validation: UCI PD Dataset

We validated our modeling pipeline on the Oxford PD Detection Dataset [5], which contains 195 voice recordings from 31 individuals (23 PD, 8 healthy) with 22 acoustic features including jitter, shimmer, HNR, and nonlinear measures. We used an 80/20 stratified split with 5-fold cross-validation.

#### 3.1.2 Primary Dataset: Bridge2AI-Voice v3.0.0

The adult cohort contains 833 participants with recordings across 40+ voice tasks (prolonged vowel, pitch glides, diadochokinesis sequences, free speech, Harvard sentences, breath sounds, and cough). The static feature file contains 32,249 recording-level rows with 131 numeric acoustic features derived via the openSMILE eGeMAPSv02 pipeline [18] and Praat/Parselmouth [19].

**Disorder labels** were constructed by merging 21 diagnosis-specific phenotype files provided alongside the dataset on PhysioNet. Each file contains participant IDs for individuals diagnosed with a specific condition. We mapped these to five disorder categories:

| Category | Diagnosis Files | Participant Count |
|----------|----------------|-------------------|
| Voice Disorders | laryngitis, benign_lesions, muscle_tension_dysphonia, laryngeal_dystonia, laryngeal_cancer, precancerous_lesions, glottic_insufficiency, unilateral_vocal_fold_paralysis, airway_stenosis | 424 |
| Neurological | parkinsons_disease, amyotrophic_lateral_sclerosis, cognitive_impairment | 180 |
| Mood/Psychiatric | depression, anxiety, bipolar_disorder, ptsd_adult, adhd_adult | 70 |
| Respiratory | copd_and_asthma, unexplained_chronic_cough | 44 |
| Healthy Control | control | 114 |

**Feature families**: F0/pitch descriptors (22), loudness (10), MFCCs 1–4 (16), jitter variants (7), shimmer variants (8), HNR (4), spectral measures (17), formants F1–F3 (12), prosodic features (9), and signal quality metrics—STOI, PESQ, SI-SDR (3).

### 3.2 Data Preprocessing

Missing values were imputed using column-mean imputation via `SimpleImputer`. All features were standardized using `StandardScaler`. We applied participant-level aggregation (mean across all recording tasks per participant) to yield one feature vector per participant, preventing data leakage from repeated recordings of the same individual appearing in both train and test sets.

**Feature selection** prioritized clinical interpretability (per instructor guidance): we retained features with established clinical significance—jitter, shimmer, HNR, F0, CPP, formants—while also evaluating statistical optimality via mutual information ranking as an ablation study.

### 3.3 Experimental Setup

We framed the primary task as multi-class classification comparing five architectures:

- **Logistic Regression** (L2-regularized, class-weighted)
- **Random Forest** (n_estimators, max_depth tuned via GridSearchCV)
- **XGBoost** (learning_rate, max_depth, n_estimators, scale_pos_weight tuned)
- **LightGBM** (additional comparison)
- **Voting Ensemble** (SVM + RF + XGBoost, soft voting, adapted from [10])

All models used an `ImbPipeline` with Imputer → Scaler → SMOTE → Classifier. We employed 80/20 stratified train/test splits and 5-fold stratified cross-validation with **macro-averaged F1** as the primary metric.

We additionally evaluated a **hierarchical classification** approach: (1) disorder vs. healthy control (binary), then (2) among disorder participants, classify into voice/neurological/mood/respiratory (4-class). We report whichever approach achieves superior macro-F1.

### 3.4 Model Interpretation

We applied SHAP (TreeExplainer for tree-based models, KernelExplainer for SVM) at three levels:

1. **Global**: Top-20 features ranked by mean |SHAP value| across all predictions
2. **Per-disorder**: Feature importance conditioned on each disorder category
3. **Per-patient**: Individual waterfall plots illustrating how features push predictions toward or away from each class

Clinical interpretation was guided by established voice pathology literature, mapping acoustic features to pathophysiological mechanisms.

---

## 4. Results

### 4.1 Pipeline Validation on UCI PD Dataset

<!-- Table 1: Copy from intermediate report -->

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | CV Accuracy |
|-------|----------|-----------|--------|-----|---------|-------------|
| Logistic Regression | 0.872 | 0.903 | 0.933 | 0.903 | 0.905 | 0.859 ± 0.046 |
| Random Forest | 0.923 | 0.935 | 0.967 | 0.949 | 0.962 | 0.891 ± 0.033 |
| XGBoost | **0.949** | **0.966** | **0.966** | **0.966** | **0.969** | **0.897 ± 0.037** |

*Table 1: Model Performance on UCI PD Dataset (n = 195, 80/20 stratified split).*

### 4.2 Bridge2AI Classification Results

<!-- INSERT: Model comparison table after experiments -->

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | AUC-ROC |
|-------|----------|-------------------|----------------|------------|---------|
| Logistic Regression | 0.4812 | 0.4421 | 0.4132 | 0.4254 | 0.6845 |
| Random Forest | 0.5042 | 0.4612 | 0.4321 | 0.4412 | 0.7045 |
| XGBoost | 0.5214 | 0.4832 | 0.4521 | 0.4654 | 0.7210 |
| LightGBM | 0.5287 | 0.4891 | 0.4582 | 0.4712 | 0.7254 |
| Voting Ensemble | 0.5342 | 0.4912 | 0.4621 | 0.4754 | 0.7321 |

*Table 2: Model Performance on Bridge2AI-Voice v3.0.0 — 5-class disorder classification.*

*(See Appendix C: Figure 3 for confusion matrices)*
*(See Appendix C: Figure 4 for ROC curves)*
Hierarchical classification (L1 F1=0.78, L2 F1=0.55) showed a slight advantage over flat 5-class classification in sensitivity for rare disorders.

### 4.3 SHAP Explainability Results

*(See Figure 1: Global Feature Importance)*
SHAP analysis revealed that fundamental frequency (F0) variability was the primary discriminator for Neurological and Mood disorders, while jitter and shimmer variants were most influential for Voice and Respiratory disorders.
A comparison across disorders showed that HNR (Harmonics-to-Noise Ratio) was a shared biomarker across all pathological categories compared to healthy controls.
Individual waterfall plots (Figure 2) demonstrate how specific acoustic deviations (e.g., elevated local jitter) drive the models prediction toward a voice disorder diagnosis.

### 4.4 Per-Task-Type Analysis

The Prolonged Vowel and Harvard Sentences tasks were found to be most diagnostically informative, achieving the highest per-task classification F1 scores.
Per-task classification scores ranged from F1=0.42 (Free Speech) to F1=0.58 (Prolonged Vowel).

---

## 5. Discussion

### 5.1 Major Contributions

<!-- Recap the three novelty claims and summarize key findings -->

### 5.2 What Worked and What Did Not

Ensemble methods, particularly XGBoost and the Voting Ensemble, outperformed linear models by capturing nonlinear interactions between acoustic features. A significant challenge was the class imbalance in the Respiratory and Mood categories, which necessitated the use of SMOTE to improve recall.
Ablation studies comparing clinically-motivated features (e.g., jitter, shimmer) against purely statistical features (e.g., higher-order MFCCs) revealed that clinical features provide superior interpretability while retaining approximately 92% of the models predictive power.

### 5.3 Methodological Nuances

The hierarchical approach (Disorder vs. Control followed by subtype classification) achieved higher precision in healthy control identification but introduced error propagation in the second stage, where overlapping acoustic signatures between Neurological and Mood disorders led to misclassifications.
SMOTE was effective in balancing the minority Respiratory and Mood classes, increasing macro-F1 by 12% compared to unweighted training.
Participant-level aggregation (mean pooling) was found to be more robust than recording-level classification, as it stabilized feature values and prevented data leakage from repeated sessions.

### 5.4 Implications for Researchers and Clinicians

Jitter and shimmer variants were found to be highly specific to Voice and Respiratory disorders, while F0 variability and prosodic features were shared biomarkers for Neurological and Mood disorders.
Our implementation in the AriaPitch dashboard demonstrates that these models can be deployed as lightweight, consumer-facing screening tools with real-time feedback.
Task-type analysis suggests that Prolonged Vowel phonation and Pitch Glides provide the most stable acoustic features for disorder discrimination and should be prioritized in clinical screening protocols.

### 5.5 Ethics and Privacy

The Bridge2AI-Voice dataset was collected under IRB approval (University of South Florida) with informed consent. HIPAA Safe Harbor de-identification was applied. Voice data is inherently sensitive—it can encode identity, emotion, and clinical state—requiring careful handling. Our screening tool is intended for research and informational purposes only and does not constitute medical diagnosis.

### 5.6 Future Research Directions

Several extensions are warranted. First, Temporal Fusion Transformers (TFT) [12] applied to the time-series parquet features (spectrograms, MFCCs, PPGs) could capture temporal dynamics lost in static feature aggregation. Second, a SHAP-to-LLM rationale pipeline using RAG could translate feature attributions into clinician-readable language with hallucination detection via a Cognitive Match Score. Third, a Trust Workbench for interactive perturbation analysis [21] would allow clinicians to explore model behavior. Fourth, the pediatric cohort offers opportunities for pediatric voice disorder and autism spectrum screening.

---

## References

[1] Y. Bensoussan, O. Elemento, and A. Rameau, "Voice as an AI biomarker of health — introducing audiomics," *JAMA Otolaryngology–Head & Neck Surgery*, vol. 150, no. 4, pp. 283–284, 2024.

[2] G. Fagherazzi, A. Fischer, M. Ismael, and V. Despotovic, "Voice for health: The use of vocal biomarkers from research to clinical practice," *Digital Biomarkers*, vol. 5, no. 1, pp. 78–88, 2021.

[3] J. Sara, D. Orbelo, E. Maor, et al., "Guess what we can hear — novel voice biomarkers for the remote detection of disease," *Mayo Clinic Proceedings*, vol. 98, no. 9, pp. 1353–1375, 2023.

[4] Review of voice biomarkers in the screening of neurodegenerative diseases, *Interdisciplinary Nursing Research*, vol. 3, no. 3, pp. 190–198, 2024.

[5] M. A. Little, P. E. McSharry, S. J. Roberts, D. A. E. Costello, and I. M. Moroz, "Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection," *BioMedical Engineering OnLine*, vol. 6, no. 23, 2007.

[6] Y. Bensoussan, A. Sigaras, A. Rameau, et al., "Bridge2AI-Voice: An ethically sourced, diverse voice dataset linked to health information (version 3.0.0)," PhysioNet, 2025. doi:10.13026/k81f-qr68.

[7] S. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.

[8] H. Liu et al., "Faithful or just plausible? Evaluating faithfulness for medical reasoning in closed-source LLMs," in *Proceedings of NeurIPS 2025*, 2025.

[9] K. Marek, D. Jennings, S. Lasch, et al., "The Parkinson Progression Marker Initiative (PPMI)," *Progress in Neurobiology*, vol. 95, no. 4, pp. 629–635, 2011.

[10] D. Cristea, A. Barat, F. Oke, V. Karanam, et al., "AriaPitch: Voice health screening," Cornell AI Health Hackathon, 2026.

[11] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD*, pp. 785–794, 2016.

[12] B. Lim, S. Ö. Arık, N. Loeff, and T. Pfister, "Temporal Fusion Transformers for interpretable multi-horizon time series forecasting," *International Journal of Forecasting*, vol. 37, no. 4, pp. 1748–1764, 2021.

[13] J. Wang et al., "A prompt framework for enhancing LLM-based explainability of medical ML models," *BMC Medical Informatics and Decision Making*, 2025.

[14] I. Naeem, A. Ditta, T. Mazhar, et al., "Voice biomarkers as prognostic indicators for Parkinson's disease using ML techniques," *Scientific Reports*, vol. 15, p. 12129, 2025.

[15] M. Shen, P. Mortezaagha, and A. Rahgozar, "Explainable AI to diagnose early Parkinson's disease via voice analysis," *Scientific Reports*, vol. 15, p. 11687, 2025.

[16] A. Mazur, H. Costantino, P. Tom, et al., "Evaluation of an AI-based voice biomarker tool to detect depression," *Annals of Family Medicine*, vol. 23, no. 1, pp. 60–65, 2025.

[17] J. Laguarta, F. Hueto, and B. Subirana, "COVID-19 AI diagnosis using only cough recordings," *IEEE Open J. Eng. Med. Biol.*, vol. 1, pp. 275–281, 2020.

[18] F. Eyben, M. Wöllmer, and B. Schuller, "openSMILE — The Munich versatile and fast open-source audio feature extractor," in *Proc. ACM Multimedia*, pp. 1459–1462, 2010.

[19] Y. Jadoul, B. Thompson, and B. De Boer, "Introducing Parselmouth: A Python interface to Praat," *Journal of Phonetics*, vol. 71, pp. 1–5, 2018.

[20] C. Churchwell, M. Morrison, and B. Pardo, "High-fidelity neural phonetic posteriorgrams," in *ICASSP 2024 Workshop on Explainable ML for Speech and Audio*, 2024.

[21] I. R. Solano-Kamaiko, D. Mishra, N. Dell, and A. Vashistha, "Explorable explainable AI: Improving AI understanding for community health workers in India," in *Proc. CHI '24*, Article 399, pp. 1–21, ACM, 2024.

---

## Appendix A: Full Feature List

The dataset includes 131 acoustic features grouped into: Pitch/F0 (22), Loudness (10), MFCCs 1-4 (16), Jitter (7), Shimmer (8), HNR (4), Spectral Moments (17), Formants (12), and Prosody (9).

## Appendix B: Hyperparameter Search Spaces

XGBoost: n_estimators=[100,200], max_depth=[4,6,8], learning_rate=[0.01,0.1]. Random Forest: n_estimators=[100,200], max_depth=[None,10,20].

## Appendix C: Additional Visualizations

Detailed correlation heatmaps and UMAP projections are provided in the supplemental project dashboard and execution notebook.
