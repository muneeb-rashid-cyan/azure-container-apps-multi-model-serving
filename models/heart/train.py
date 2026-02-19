"""
Heart Disease prediction model training.
Dataset: UCI Heart Disease Dataset (Cleveland)
Target: Multi-class 0-4 (0=No Disease, 1-4=Disease levels)
"""
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
MODEL_PATH   = Path(__file__).parent / "model.joblib"
META_PATH    = Path(__file__).parent / "model_meta.json"


def load_or_generate_data() -> pd.DataFrame:
    data_path = Path(__file__).parent.parent.parent / "data" / "heart.csv"

    if data_path.exists():
        print(f"Loading real dataset from {data_path}")
        df = pd.read_csv(data_path)
        df = df.rename(columns={
            "age":      "age",
            "chol":     "cholesterol",
            "trestbps": "blood_pressure",
            "thalach":  "heart_rate",
            "target":   "target",
        })
        return df[["age", "cholesterol", "blood_pressure", "heart_rate", "target"]].dropna()

    print("Generating synthetic heart disease data")
    np.random.seed(RANDOM_STATE)
    n = 1000
    df = pd.DataFrame({
        "age":            np.clip(np.random.normal(54, 9, n),   29, 77 ).astype(int),
        "cholesterol":    np.clip(np.random.normal(246, 52, n), 126, 564).astype(int),
        "blood_pressure": np.clip(np.random.normal(131, 18, n), 94, 200).astype(int),
        "heart_rate":     np.clip(np.random.normal(150, 23, n), 71, 202).astype(int),
    })

    risk_score = (
        0.03  * df["age"]
        + 0.005 * df["cholesterol"]
        + 0.01  * df["blood_pressure"]
        - 0.005 * df["heart_rate"]
        + np.random.normal(0, 0.5, n)
    )

    # qcut splits by quantiles → each class guaranteed ~200 samples
    df["target"] = pd.qcut(
        risk_score,
        q=5,
        labels=[0, 1, 2, 3, 4],
    ).astype(int)

    # Sanity check — print class distribution before returning
    print(f"Class distribution:\n{df['target'].value_counts().sort_index()}\n")
    return df

def train():
    df = load_or_generate_data()

    X = df[["age", "cholesterol", "blood_pressure", "heart_rate"]]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    pipeline.fit(X_train, y_train)

    y_pred   = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nHeart Disease Model Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipeline, MODEL_PATH)
    meta = {
        "model_name":    "heart-disease-prediction",
        "algorithm":     "RandomForestClassifier",
        "accuracy":      round(accuracy, 4),
        "features":      ["age", "cholesterol", "blood_pressure", "heart_rate"],
        "classes":       ["Level 0 - No Disease", "Level 1", "Level 2", "Level 3", "Level 4 - Severe"],
        "training_size": len(X_train),
        "test_size":     len(X_test),
        "version":       "1.0.0",
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"\nModel saved  → {MODEL_PATH}")
    print(f"Metadata saved → {META_PATH}")


if __name__ == "__main__":
    train()