"""
Preprocessing Utility
Feature engineering, scaling, imputation, and clinical feature selection.
Adapted from ariapitch server/services/preprocessing.py patterns.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from utils.data_loader import get_feature_columns, get_feature_families


# Clinically meaningful features (prioritized per TA feedback)
CLINICAL_FEATURES = [
    # Jitter (vocal fold irregularity)
    "jitterLocal_sma3nz_amean", "local_jitter", "rap_jitter", "ppq5_jitter",
    # Shimmer (amplitude perturbation)
    "shimmerLocaldB_sma3nz_amean", "local_shimmer", "localDB_shimmer", "apq3_shimmer", "apq5_shimmer",
    # HNR (voice clarity)
    "HNRdBACF_sma3nz_amean", "mean_hnr_db",
    # F0 / Pitch
    "F0semitoneFrom27.5Hz_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2", "mean_f0_hertz", "std_f0_hertz",
    # CPP (cepstral peak prominence)
    "cepstral_peak_prominence_mean",
    # Formants
    "F1frequency_sma3nz_amean", "F2frequency_sma3nz_amean", "F3frequency_sma3nz_amean",
    # Loudness
    "loudness_sma3_amean", "mean_intensity_db",
    # Spectral
    "spectral_slope", "spectral_tilt", "spectral_gravity",
    # MFCCs
    "mfcc1_sma3_amean", "mfcc2_sma3_amean", "mfcc3_sma3_amean", "mfcc4_sma3_amean",
    # Prosodic
    "speaking_rate", "articulation_rate", "phonation_ratio",
    # Quality
    "stoi", "pesq", "si_sdr",
]


def preprocess_features(df: pd.DataFrame, feature_cols: list = None,
                        use_clinical_only: bool = False) -> tuple:
    """
    Preprocess features: impute missing values, scale.

    Returns:
        (X_processed: np.ndarray, feature_names: list, scaler, imputer)
    """
    if feature_cols is None:
        feature_cols = get_feature_columns(df)

    if use_clinical_only:
        feature_cols = [c for c in CLINICAL_FEATURES if c in df.columns]

    X = df[feature_cols].copy()

    # Impute missing values with column mean
    imputer = SimpleImputer(strategy="mean")
    X_imputed = imputer.fit_transform(X)

    # StandardScaler normalization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    return X_scaled, feature_cols, scaler, imputer


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived clinical features."""
    df = df.copy()

    # F0 range
    if "F0semitoneFrom27.5Hz_sma3nz_percentile80.0" in df.columns:
        df["f0_range"] = (
            df.get("F0semitoneFrom27.5Hz_sma3nz_percentile80.0", 0) -
            df.get("F0semitoneFrom27.5Hz_sma3nz_percentile20.0", 0)
        )

    # Jitter-to-shimmer ratio
    if "local_jitter" in df.columns and "local_shimmer" in df.columns:
        df["jitter_shimmer_ratio"] = df["local_jitter"] / (df["local_shimmer"] + 1e-10)

    # HNR-to-CPP ratio
    if "mean_hnr_db" in df.columns and "cepstral_peak_prominence_mean" in df.columns:
        df["hnr_cpp_ratio"] = df["mean_hnr_db"] / (df["cepstral_peak_prominence_mean"] + 1e-10)

    # Formant dispersion (F3 - F1)
    if "F3frequency_sma3nz_amean" in df.columns and "F1frequency_sma3nz_amean" in df.columns:
        df["formant_dispersion"] = df["F3frequency_sma3nz_amean"] - df["F1frequency_sma3nz_amean"]

    return df
