"""
Diabetes prediction model training.
Dataset: Pima Indians Diabetes Dataset
Target: Binary classification (0=No Diabetes, 1=Diabetes)
"""
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# ── reproducibility ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
MODEL_PATH   = Path(__file__).parent / "model.joblib"
META_PATH    = Path(__file__).parent / "model_meta.json"


def load_or_generate_data() -> pd.DataFrame:
    """
    Try to load real dataset from data/ directory.
    Falls back to synthetic data that mirrors Pima statistics.
    """
    data_path = Path(__file__).parent.parent.parent / "data" / "diabetes.csv"

    if data_path.exists():
        print(f"Loading real dataset from {data_path}")
        df = pd.read_csv(data_path)
        # Pima dataset has zeros as missing values in medical columns — replace with median
        cols_with_zeros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        for col in cols_with_zeros:
            df[col] = df[col].replace(0, np.nan)
            df[col].fillna(df[col].median(), inplace=True)
        # Standardize column names
        df = df.rename(columns={
            "Glucose":       "glucose",
            "BMI":           "bmi",
            "Age":           "age",
            "BloodPressure": "blood_pressure",
            "Outcome":       "target",
        })
        return df[["glucose", "bmi", "age", "blood_pressure", "target"]]

    print("Real dataset not found — generating synthetic data (mirrors Pima statistics)")
    np.random.seed(RANDOM_STATE)
    n = 768
    df = pd.DataFrame({
        "glucose":        np.clip(np.random.normal(121, 32, n), 44, 199),
        "bmi":            np.clip(np.random.normal(32, 7.9, n), 18, 67),
        "age":            np.clip(np.random.normal(33, 11.8, n), 21, 81),
        "blood_pressure": np.clip(np.random.normal(69, 19, n), 24, 122),
    })
    # Logistic relationship → realistic ~35% positive rate
    log_odds = (
        -6
        + 0.035 * df["glucose"]
        + 0.08  * df["bmi"]
        + 0.02  * df["age"]
        - 0.01  * df["blood_pressure"]
        + np.random.normal(0, 0.5, n)
    )
    df["target"] = (1 / (1 + np.exp(-log_odds)) > 0.5).astype(int)
    return df


def train():
    df = load_or_generate_data()

    X = df[["glucose", "bmi", "age", "blood_pressure"]]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Pipeline: scale → classify
    pipeline = Pipeline([
        ("scaler",    StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    pipeline.fit(X_train, y_train)

    # ── evaluation ───────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nDiabetes Model Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    # ── persist ──────────────────────────────────────────────────────────────
    joblib.dump(pipeline, MODEL_PATH)
    meta = {
        "model_name":    "diabetes-prediction",
        "algorithm":     "LogisticRegression",
        "accuracy":      round(accuracy, 4),
        "features":      ["glucose", "bmi", "age", "blood_pressure"],
        "classes":       ["No Diabetes", "Diabetes"],
        "training_size": len(X_train),
        "test_size":     len(X_test),
        "version":       "1.0.0",
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"\nModel saved  → {MODEL_PATH}")
    print(f"Metadata saved → {META_PATH}")


if __name__ == "__main__":
    train()