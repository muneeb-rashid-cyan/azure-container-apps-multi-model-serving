"""
Hospital Stay Duration prediction — Regression.
Synthetic dataset: realistic distribution based on medical literature.
"""
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

RANDOM_STATE = 42
MODEL_PATH   = Path(__file__).parent / "model.joblib"
META_PATH    = Path(__file__).parent / "model_meta.json"

DIAGNOSIS_CATEGORIES = ["surgery", "infection", "cardiac", "respiratory", "trauma", "other"]


def generate_data(n: int = 2000) -> pd.DataFrame:
    """Generate synthetic but medically plausible hospital stay data."""
    np.random.seed(RANDOM_STATE)

    age             = np.clip(np.random.normal(55, 20, n), 1, 95).astype(int)
    diagnosis       = np.random.choice(DIAGNOSIS_CATEGORIES, n, p=[0.25, 0.20, 0.20, 0.15, 0.10, 0.10])
    previous_visits = np.random.poisson(2, n)

    # Base days per diagnosis (approximate clinical averages)
    base_days = {
        "surgery":     7.0,
        "infection":   5.0,
        "cardiac":     4.5,
        "respiratory": 3.5,
        "trauma":      6.0,
        "other":       3.0,
    }
    days = np.array([base_days[d] for d in diagnosis])
    days += 0.05  * age                      # older patients stay longer
    days += 0.3   * previous_visits          # comorbidities
    days += np.random.normal(0, 1.5, n)      # natural variance
    days  = np.clip(days, 1, 30).round(1)

    return pd.DataFrame({
        "age":             age,
        "diagnosis":       diagnosis,
        "previous_visits": previous_visits,
        "stay_days":       days,
    })


def train():
    data_path = Path(__file__).parent.parent.parent / "data" / "hospital_stay.csv"
    if data_path.exists():
        print(f"Loading dataset from {data_path}")
        df = pd.read_csv(data_path)
    else:
        print("Generating synthetic hospital stay data")
        df = generate_data()
        # Save for reproducibility
        data_path.parent.mkdir(exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"Synthetic data saved → {data_path}")

    X = df[["age", "diagnosis", "previous_visits"]]
    y = df["stay_days"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    numeric_features     = ["age", "previous_visits"]
    categorical_features = ["diagnosis"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(),                          numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),   categorical_features),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor",    Ridge(alpha=1.0)),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)
    print(f"\nHospital Stay Model | MAE={mae:.2f} days | R²={r2:.4f}")

    joblib.dump(pipeline, MODEL_PATH)
    meta = {
        "model_name":          "hospital-stay-prediction",
        "algorithm":           "Ridge Regression",
        "mae_days":            round(mae, 2),
        "r2_score":            round(r2, 4),
        "features":            ["age", "diagnosis", "previous_visits"],
        "diagnosis_categories": DIAGNOSIS_CATEGORIES,
        "training_size":       len(X_train),
        "test_size":           len(X_test),
        "version":             "1.0.0",
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    train()