"""Heart Disease Prediction FastAPI Service — port 8002."""
import json
import time
import joblib
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "model.joblib"
META_PATH  = Path(__file__).parent / "model_meta.json"

model      = None
model_meta = {}
start_time = time.time()

RISK_LABELS = {
    0: "Level 0 - No Disease",
    1: "Level 1 - Mild Risk",
    2: "Level 2 - Moderate Risk",
    3: "Level 3 - High Risk",
    4: "Level 4 - Severe Risk",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_meta
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run train.py first.")
    model      = joblib.load(MODEL_PATH)
    model_meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    print(f"[Heart Service] Model loaded | accuracy={model_meta.get('accuracy')}")
    yield


app = FastAPI(
    title="Heart Disease Prediction Service",
    description="Predicts heart disease risk level (0-4) using Random Forest",
    version="1.0.0",
    lifespan=lifespan,
)


class HeartInput(BaseModel):
    age:            int   = Field(..., ge=29,  le=77,  description="Patient age")
    cholesterol:    int   = Field(..., ge=126, le=564, description="Serum cholesterol (mg/dl)")
    blood_pressure: int   = Field(..., ge=94,  le=200, description="Resting blood pressure (mm Hg)")
    heart_rate:     int   = Field(..., ge=71,  le=202, description="Max heart rate achieved")

    model_config = {
        "json_schema_extra": {
            "example": {"age": 55, "cholesterol": 240, "blood_pressure": 140, "heart_rate": 150}
        }
    }


class HeartPrediction(BaseModel):
    prediction:    str
    risk_level:    int
    risk_score:    float
    model_version: str


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "heart-disease-prediction",
        "uptime_seconds": round(time.time() - start_time, 1),
        "model_loaded": model is not None,
    }


@app.get("/info")
def info():
    return {"service": "heart-disease-prediction", **model_meta}


@app.post("/predict", response_model=HeartPrediction)
def predict(data: HeartInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features   = np.array([[data.age, data.cholesterol, data.blood_pressure, data.heart_rate]])
    risk_level = int(model.predict(features)[0])
    # risk_score = max probability across classes as a confidence measure
    risk_score = float(np.max(model.predict_proba(features)[0]))

    return HeartPrediction(
        prediction=RISK_LABELS[risk_level],
        risk_level=risk_level,
        risk_score=round(risk_score, 4),
        model_version=model_meta.get("version", "1.0.0"),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8002, reload=True)