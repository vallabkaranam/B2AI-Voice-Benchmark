"""
Data Loader Utility
Loads Bridge2AI-Voice v3.0.0 static features and phenotype diagnosis files.
Constructs the multi-class disorder taxonomy by merging diagnosis TSVs.
"""
import os
import glob
import pandas as pd
import numpy as np
import streamlit as st

# Disorder category mapping: diagnosis filename -> category
DIAGNOSIS_TO_CATEGORY = {
    # Voice Disorders
    "laryngitis": "Voice",
    "benign_lesions": "Voice",
    "muscle_tension_dysphonia": "Voice",
    "laryngeal_dystonia": "Voice",
    "laryngeal_cancer": "Voice",
    "precancerous_lesions": "Voice",
    "glottic_insufficiency": "Voice",
    "unilateral_vocal_fold_paralysis": "Voice",
    "airway_stenosis": "Voice",
    # Neurological / Neurodegenerative
    "parkinsons_disease": "Neurological",
    "amyotrophic_lateral_sclerosis": "Neurological",
    "cognitive_impairment": "Neurological",
    # Mood / Psychiatric
    "depression": "Mood",
    "anxiety": "Mood",
    "bipolar_disorder": "Mood",
    "ptsd_adult": "Mood",
    "adhd_adult": "Mood",
    # Respiratory
    "copd_and_asthma": "Respiratory",
    "unexplained_chronic_cough": "Respiratory",
    # Control
    "control": "Control",
}

# Columns that are not features
META_COLS = ["participant_id", "session_id", "task_name", "transcription"]


def find_data_paths():
    """Auto-detect dataset paths relative to the project root."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    project_root = os.path.dirname(base)

    data_dir = os.path.join(
        project_root,
        "ML Health", "diana-notebooks-dataset",
        "B2AI Dataset", "B2AI Dataset", "adult",
    )

    features_path = os.path.join(data_dir, "features", "static_features.tsv")
    phenotype_dir = os.path.join(data_dir, "phenotype")
    diagnosis_dir = os.path.join(phenotype_dir, "diagnosis")
    demographics_path = os.path.join(phenotype_dir, "demographics", "demographics.tsv")

    return {
        "features": features_path,
        "diagnosis_dir": diagnosis_dir,
        "demographics": demographics_path,
        "phenotype_dir": phenotype_dir,
    }


@st.cache_data(show_spinner="Loading static features...")
def load_static_features(path: str = None) -> pd.DataFrame:
    """Load the static_features.tsv file."""
    if path is None:
        path = find_data_paths()["features"]
    df = pd.read_csv(path, sep="\t")
    return df


@st.cache_data(show_spinner="Building disorder labels...")
def build_disorder_labels(diagnosis_dir: str = None) -> pd.DataFrame:
    """
    Build disorder category labels from diagnosis TSV files.
    Each diagnosis file contains participant_ids for that condition.
    Returns a DataFrame with columns: participant_id, diagnosis, disorder_category.
    """
    if diagnosis_dir is None:
        diagnosis_dir = find_data_paths()["diagnosis_dir"]

    records = []
    tsv_files = glob.glob(os.path.join(diagnosis_dir, "*.tsv"))

    for tsv_path in tsv_files:
        diagnosis_name = os.path.splitext(os.path.basename(tsv_path))[0]
        category = DIAGNOSIS_TO_CATEGORY.get(diagnosis_name)
        if category is None:
            continue

        try:
            df = pd.read_csv(tsv_path, sep="\t")
            if "participant_id" not in df.columns:
                continue
            pids = df["participant_id"].unique()
            for pid in pids:
                records.append({
                    "participant_id": str(pid),
                    "diagnosis": diagnosis_name,
                    "disorder_category": category,
                })
        except Exception:
            continue

    labels_df = pd.DataFrame(records)

    if labels_df.empty:
        return labels_df

    # Handle participants appearing in multiple diagnosis files:
    # Priority: specific diagnosis > psychiatric_history > control
    # Keep the first non-control, non-psychiatric_history diagnosis
    priority = {
        "Control": 0,
        "Respiratory": 3,
        "Mood": 2,
        "Neurological": 4,
        "Voice": 5,
    }
    labels_df["priority"] = labels_df["disorder_category"].map(priority).fillna(1)
    labels_df = labels_df.sort_values("priority", ascending=False)
    labels_df = labels_df.drop_duplicates(subset="participant_id", keep="first")
    labels_df = labels_df.drop(columns=["priority"])

    return labels_df


@st.cache_data(show_spinner="Loading demographics...")
def load_demographics(path: str = None) -> pd.DataFrame:
    """Load demographics.tsv if available."""
    if path is None:
        path = find_data_paths()["demographics"]
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, sep="\t")
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner="Merging features and labels...")
def load_labeled_dataset(features_path: str = None, diagnosis_dir: str = None,
                         aggregate_by_participant: bool = True) -> pd.DataFrame:
    """
    Load features, build labels, merge into a single labeled dataset.

    If aggregate_by_participant=True, computes mean features per participant
    (prevents data leakage from repeated recordings in train/test).
    """
    features_df = load_static_features(features_path)
    labels_df = build_disorder_labels(diagnosis_dir)

    if labels_df.empty:
        st.warning("No diagnosis labels found. Check phenotype directory.")
        return features_df

    # Ensure participant_id types match
    features_df["participant_id"] = features_df["participant_id"].astype(str)
    labels_df["participant_id"] = labels_df["participant_id"].astype(str)

    # Get numeric feature columns
    feature_cols = [c for c in features_df.columns if c not in META_COLS]

    if aggregate_by_participant:
        # Aggregate: mean features per participant
        numeric_cols = features_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        agg_df = features_df.groupby("participant_id")[numeric_cols].mean().reset_index()
        merged = agg_df.merge(labels_df[["participant_id", "disorder_category", "diagnosis"]],
                              on="participant_id", how="inner")
    else:
        merged = features_df.merge(
            labels_df[["participant_id", "disorder_category", "diagnosis"]],
            on="participant_id", how="inner",
        )

    return merged


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return list of numeric feature column names (exclude metadata + label cols)."""
    exclude = set(META_COLS + ["disorder_category", "diagnosis", "label", "cluster"])
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]


def get_feature_families() -> dict:
    """Return feature family groupings for clinical interpretation."""
    return {
        "F0 / Pitch": [
            "F0semitoneFrom27.5Hz_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
            "F0semitoneFrom27.5Hz_sma3nz_percentile20.0", "F0semitoneFrom27.5Hz_sma3nz_percentile50.0",
            "F0semitoneFrom27.5Hz_sma3nz_percentile80.0", "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2",
            "mean_f0_hertz", "std_f0_hertz",
        ],
        "Jitter": [
            "jitterLocal_sma3nz_amean", "jitterLocal_sma3nz_stddevNorm",
            "local_jitter", "localabsolute_jitter", "rap_jitter", "ppq5_jitter", "ddp_jitter",
        ],
        "Shimmer": [
            "shimmerLocaldB_sma3nz_amean", "shimmerLocaldB_sma3nz_stddevNorm",
            "local_shimmer", "localDB_shimmer", "apq3_shimmer", "apq5_shimmer",
            "apq11_shimmer", "dda_shimmer",
        ],
        "HNR": [
            "HNRdBACF_sma3nz_amean", "HNRdBACF_sma3nz_stddevNorm",
            "mean_hnr_db", "std_hnr_db",
        ],
        "Loudness": [
            "loudness_sma3_amean", "loudness_sma3_stddevNorm",
            "loudness_sma3_percentile20.0", "loudness_sma3_percentile50.0",
            "loudness_sma3_percentile80.0", "mean_intensity_db", "std_intensity_db",
        ],
        "MFCCs": [
            "mfcc1_sma3_amean", "mfcc2_sma3_amean", "mfcc3_sma3_amean", "mfcc4_sma3_amean",
            "mfcc1V_sma3nz_amean", "mfcc2V_sma3nz_amean", "mfcc3V_sma3nz_amean", "mfcc4V_sma3nz_amean",
        ],
        "Spectral": [
            "spectralFlux_sma3_amean", "alphaRatioV_sma3nz_amean",
            "hammarbergIndexV_sma3nz_amean", "spectral_gravity", "spectral_std_dev",
            "spectral_skewness", "spectral_kurtosis", "spectral_slope", "spectral_tilt",
        ],
        "Formants": [
            "F1frequency_sma3nz_amean", "F2frequency_sma3nz_amean", "F3frequency_sma3nz_amean",
            "mean_f1_loc", "mean_f2_loc",
        ],
        "Prosodic": [
            "speaking_rate", "articulation_rate", "phonation_ratio", "pause_rate",
            "mean_pause_duration", "VoicedSegmentsPerSec", "MeanVoicedSegmentLengthSec",
        ],
        "CPP": ["cepstral_peak_prominence_mean", "cepstral_peak_prominence_std"],
        "Quality (STOI/PESQ/SI-SDR)": ["stoi", "pesq", "si_sdr"],
    }
