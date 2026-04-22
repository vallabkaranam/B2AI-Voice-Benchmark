"""
Models Utility
Training pipelines adapted from ariapitch classifier.py.
Supports multi-class disorder classification with SMOTE.
"""
import numpy as np
import pandas as pd
import joblib
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


def get_available_models() -> dict:
    """Return dict of model_name -> model constructor."""
    models = {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42, multi_class="multinomial"
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=None, class_weight="balanced", random_state=42
        ),
        "SVM": lambda: SVC(
            C=10, gamma="scale", probability=True, class_weight="balanced", random_state=42
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = lambda: XGBClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=8,
            random_state=42, eval_metric="mlogloss", verbosity=0, use_label_encoder=False
        )
    if HAS_LGBM:
        models["LightGBM"] = lambda: LGBMClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=-1,
            class_weight="balanced", random_state=42, verbosity=-1
        )
    # Voting Ensemble (ariapitch pattern)
    if HAS_XGB:
        models["Voting Ensemble"] = lambda: VotingClassifier(
            estimators=[
                ("svm", SVC(C=10, gamma="scale", probability=True, random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
                ("xgb", XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=8,
                                      random_state=42, eval_metric="mlogloss", verbosity=0,
                                      use_label_encoder=False)),
            ],
            voting="soft",
        )
    return models


def build_pipeline(classifier, use_smote: bool = True):
    """Build an ImbPipeline: Imputer -> Scaler -> (SMOTE) -> Classifier."""
    steps = [
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=42)))
    steps.append(("classifier", classifier))
    return ImbPipeline(steps)


def train_and_evaluate(X, y, model_name: str, test_size: float = 0.2,
                       use_smote: bool = True, n_cv_folds: int = 5) -> dict:
    """
    Train a model and return comprehensive evaluation metrics.
    """
    models = get_available_models()
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
    )

    # Build pipeline
    classifier = models[model_name]()
    pipe = build_pipeline(classifier, use_smote=use_smote)

    # Train
    start_time = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - start_time

    # Predict
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    auc = None
    if y_prob is not None and len(class_names) > 2:
        try:
            auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
        except Exception:
            auc = None
    elif y_prob is not None:
        try:
            auc = roc_auc_score(y_test, y_prob[:, 1])
        except Exception:
            auc = None

    # Cross-validation
    cv_scores = None
    try:
        cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
    except Exception:
        pass

    # Classification report
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "model_name": model_name,
        "pipeline": pipe,
        "label_encoder": le,
        "class_names": list(class_names),
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
        "auc_roc": auc,
        "cv_f1_mean": float(cv_scores.mean()) if cv_scores is not None else None,
        "cv_f1_std": float(cv_scores.std()) if cv_scores is not None else None,
        "train_time_sec": train_time,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "X_test": X_test,
    }


def train_all_models(X, y, test_size=0.2, use_smote=True) -> list:
    """Train all available models and return list of result dicts."""
    models = get_available_models()
    results = []
    for name in models:
        try:
            result = train_and_evaluate(X, y, name, test_size, use_smote)
            results.append(result)
        except Exception as e:
            results.append({"model_name": name, "error": str(e)})
    return results


def save_model(result: dict, path: str):
    """Save trained model to disk."""
    joblib.dump({
        "pipeline": result["pipeline"],
        "label_encoder": result["label_encoder"],
        "class_names": result["class_names"],
        "metrics": {
            "accuracy": result["accuracy"],
            "f1_macro": result["f1_macro"],
            "auc_roc": result["auc_roc"],
        },
    }, path)
