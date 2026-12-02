"""Risk category prediction tool. Returns JSON (string or dict) for the assistant to use."""
import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "diabetes_model.pkl"
_bundle = None


def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def _risk_category(p: float) -> str:
    if p < 0.20:
        return "Low"
    if p < 0.50:
        return "Moderate"
    return "High"


def _clean_input(d: dict) -> dict:
    gender = str(d["gender"]).strip().title()
    if gender not in ("Male", "Female"):
        raise ValueError("gender must be 'Male' or 'Female'")
    smoking = str(d.get("smoking_history", "unknown")).strip().lower()
    smoking = {"no info": "unknown", "not current": "former", "ever": "former"}.get(smoking, smoking)
    if smoking not in ("never", "former", "current", "unknown"):
        raise ValueError("smoking_history must be never/former/current/unknown")
    row = {
        "gender": gender,
        "age": min(max(float(d["age"]), 1), 100),
        "hypertension": int(d["hypertension"]),
        "heart_disease": int(d["heart_disease"]),
        "smoking_history": smoking,
        "bmi": min(max(float(d["bmi"]), 12), 60),
        "HbA1c_level": min(max(float(d["HbA1c_level"]), 3), 15),
        "blood_glucose_level": min(max(float(d["blood_glucose_level"]), 40), 500),
    }
    return row


def predict_diabetes_risk(patient: dict, as_json: bool = True):
    """patient keys: gender, age, hypertension(0/1), heart_disease(0/1),
    smoking_history, bmi, HbA1c_level, blood_glucose_level"""
    try:
        b = _load()
        row = _clean_input(patient)
        p = float(b["model"].predict_proba(pd.DataFrame([row])[b["features"]])[0, 1])
        p = min(max(p, 0.001), 0.999)               # never claim 0% / 100% certainty
        label = int(p >= b["threshold"])
        confidence = p if label else 1 - p          # confidence in the predicted class
        out = {
            "prediction": "Diabetes" if label else "No Diabetes",
            "risk_category": _risk_category(p),
            "diabetes_probability_pct": round(p * 100, 2),
            "confidence_pct": round(confidence * 100, 2),
            "input": row,
        }
    except Exception as e:
        out = {"error": str(e)}
    return json.dumps(out, indent=2) if as_json else out


if __name__ == "__main__":
    print(predict_diabetes_risk({"gender": "Female", "age": 54, "hypertension": 1,
        "heart_disease": 0, "smoking_history": "former", "bmi": 31.2,
        "HbA1c_level": 7.1, "blood_glucose_level": 190}))
    print(predict_diabetes_risk({"gender": "Male", "age": 25, "hypertension": 0,
        "heart_disease": 0, "smoking_history": "never", "bmi": 22.5,
        "HbA1c_level": 5.0, "blood_glucose_level": 95}))
    print(predict_diabetes_risk({
    "gender": "Male", "age": 50, "hypertension": 0, "heart_disease": 0,
    "smoking_history": "never", "bmi": 27, "HbA1c_level": 6.5,
    "blood_glucose_level": 140}))