"""
Diabetes Prediction FastAPI Service.
Runs on port 8001 locally; port 80 inside Docker/K8s.
"""
import json
import time
import joblib
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

# ── paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent / "model.joblib"
META_PATH  = Path(__file__).parent / "model_meta.json"

# ── global state (loaded once at startup) ────────────────────────────────────
model      = None
model_meta = {}
start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup; release on shutdown."""
    global model, model_meta
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )
    model      = joblib.load(MODEL_PATH)
    model_meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    print(f"[Diabetes Service] Model loaded | accuracy={model_meta.get('accuracy')}")
    yield
    print("[Diabetes Service] Shutting down")


app = FastAPI(
    title="Diabetes Prediction Service",
    description="Predicts diabetes risk using Logistic Regression",
    version="1.0.0",
    lifespan=lifespan,
)


# ── schemas ───────────────────────────────────────────────────────────────────
class DiabetesInput(BaseModel):
    glucose:        float = Field(..., ge=44,  le=199, description="Plasma glucose (mg/dL)")
    bmi:            float = Field(..., ge=10,  le=70,  description="Body Mass Index")
    age:            float = Field(..., ge=21,  le=81,  description="Age in years")
    blood_pressure: float = Field(..., ge=24,  le=122, description="Diastolic BP (mm Hg)")

    @field_validator("glucose", "bmi", "age", "blood_pressure")
    @classmethod
    def must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Value must be positive")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "glucose": 120,
                "bmi": 28.5,
                "age": 45,
                "blood_pressure": 80,
            }
        }
    }


class DiabetesPrediction(BaseModel):
    prediction:  str
    probability: float
    risk_level:  str
    model_version: str


# ── endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "diabetes-prediction",
        "uptime_seconds": round(time.time() - start_time, 1),
        "model_loaded": model is not None,
    }


@app.get("/info")
def info():
    return {
        "service": "diabetes-prediction",
        "description": "Predicts diabetes risk from glucose, BMI, age, and blood pressure",
        **model_meta,
    }


@app.post("/predict", response_model=DiabetesPrediction)
def predict(data: DiabetesInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = np.array([[data.glucose, data.bmi, data.age, data.blood_pressure]])

    prediction_idx   = int(model.predict(features)[0])
    prediction_proba = float(model.predict_proba(features)[0][1])  # prob of Diabetes
    prediction_label = "Diabetes" if prediction_idx == 1 else "No Diabetes"

    risk_level = (
        "High"   if prediction_proba >= 0.7 else
        "Medium" if prediction_proba >= 0.4 else
        "Low"
    )

    return DiabetesPrediction(
        prediction=prediction_label,
        probability=round(prediction_proba, 4),
        risk_level=risk_level,
        model_version=model_meta.get("version", "1.0.0"),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)