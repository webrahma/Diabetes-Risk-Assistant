"""Data cleaning, model selection, training and saving for the diabetes model.

Run:  python -m ml.train      (from the project root)   or   python train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "diabetes.csv"
MODEL_PATH = BASE / "diabetes_model.pkl"
METRICS_PATH = BASE / "metrics.json"
SEED = 42

NUM = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
BIN = ["hypertension", "heart_disease"]
CAT = ["gender", "smoking_history"]
FEATURES = NUM + BIN + CAT
TARGET = "diabetes"


# ----------------------------------------------------------------- cleaning
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()                      # remove exact duplicate rows
    df = df.dropna()                               # (none in this file, kept for safety)

    # text normalisation
    df["gender"] = df["gender"].str.strip().str.title()
    df = df[df["gender"].isin(["Male", "Female"])]  # drop 18 'Other' rows (too few to learn from)

    # smoking: 6 messy labels -> 4 clean ones
    df["smoking_history"] = (df["smoking_history"].str.strip().str.lower()
                             .replace({"no info": "unknown", "not current": "former",
                                       "ever": "former"}))

    # clip physiologically implausible extremes instead of deleting patients
    df["bmi"] = df["bmi"].clip(12, 60)
    df["age"] = df["age"].clip(1, 100)
    df["HbA1c_level"] = df["HbA1c_level"].clip(3, 15)
    df["blood_glucose_level"] = df["blood_glucose_level"].clip(40, 500)

    print(f"Cleaning: {n0} rows -> {len(df)} rows")
    return df.reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("bin", "passthrough", BIN),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CAT),
    ])


def candidates():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                               n_jobs=-1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=400, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
            random_state=SEED),
    }


def best_threshold(y, p):
    """Probability cut-off that maximises F1 (balances precision/recall on the rare class)."""
    ts = np.arange(0.2, 0.8, 0.01)
    return float(ts[int(np.argmax([f1_score(y, p >= t) for t in ts]))])


# ----------------------------------------------------------------- training
def main():
    df = clean_data(pd.read_csv(DATA_PATH))
    X, y = df[FEATURES], df[TARGET]

    # split BEFORE any fitting; dedup above prevents train/test leakage
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr,
                                                  random_state=SEED)

    # 1) compare models with 5-fold CV on training data (ROC-AUC)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = {}
    for name, clf in candidates().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        scores[name] = float(s.mean())
        print(f"{name:22s} CV ROC-AUC = {s.mean():.4f} (+/- {s.std():.4f})")
    best_name = max(scores, key=scores.get)
    print("Best model:", best_name)

    # 2) pick decision threshold on a validation split
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", candidates()[best_name])])
    pipe.fit(X_fit, y_fit)
    threshold = best_threshold(y_val, pipe.predict_proba(X_val)[:, 1])

    # 3) final model: probability-calibrated so confidence % is trustworthy
    final = CalibratedClassifierCV(
        Pipeline([("prep", build_preprocessor()), ("clf", candidates()[best_name])]),
        method="sigmoid", cv=5)
    final.fit(X_tr, y_tr)

    # 4) honest evaluation on untouched test set
    proba = final.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "best_model": best_name,
        "cv_roc_auc": scores,
        "threshold": threshold,
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred),
        "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, proba),
        "brier_score": brier_score_loss(y_te, proba),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
        "train_rows": len(X_tr), "test_rows": len(X_te),
    }
    print(classification_report(y_te, pred, target_names=["No diabetes", "Diabetes"]))
    print(json.dumps({k: v for k, v in metrics.items() if k != "cv_roc_auc"}, indent=2))

    joblib.dump({"model": final, "threshold": threshold, "features": FEATURES,
                 "metrics": metrics}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print("Saved ->", MODEL_PATH)


if __name__ == "__main__":
    main()
