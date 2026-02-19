"""Hospital Stay Duration FastAPI Service — port 8003."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

MODEL_PATH = Path(__file__).parent / "model.joblib"
META_PATH  = Path(__file__).parent / "model_meta.json"

model      = None
model_meta = {}
start_time = time.time()

DiagnosisType = Literal["surgery", "infection", "cardiac", "respiratory", "trauma", "other"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_meta
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run train.py first.")
    model      = joblib.load(MODEL_PATH)
    model_meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    print(f"[Hospital Stay Service] Model loaded | MAE={model_meta.get('mae_days')} days")
    yield


app = FastAPI(
    title="Hospital Stay Prediction Service",
    description="Predicts patient hospital stay duration using Ridge Regression",
    version="1.0.0",
    lifespan=lifespan,
)


class StayInput(BaseModel):
    age:             int          = Field(..., ge=1, le=95,  description="Patient age")
    diagnosis:       DiagnosisType = Field(...,                description="Primary diagnosis category")
    previous_visits: int          = Field(..., ge=0, le=50,  description="Number of previous hospital visits")

    model_config = {
        "json_schema_extra": {
            "example": {"age": 65, "diagnosis": "surgery", "previous_visits": 3}
        }
    }


class StayPrediction(BaseModel):
    predicted_days: float
    confidence_range: dict   # low/high estimate
    model_version:  str


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "hospital-stay-prediction",
        "uptime_seconds": round(time.time() - start_time, 1),
        "model_loaded": model is not None,
    }


@app.get("/info")
def info():
    return {"service": "hospital-stay-prediction", **model_meta}


@app.post("/predict", response_model=StayPrediction)
def predict(data: StayInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df         = pd.DataFrame([{
        "age":             data.age,
        "diagnosis":       data.diagnosis,
        "previous_visits": data.previous_visits,
    }])
    prediction = float(model.predict(df)[0])
    prediction = max(1.0, round(prediction, 1))

    mae = model_meta.get("mae_days", 1.5)

    return StayPrediction(
        predicted_days=prediction,
        confidence_range={
            "low":  round(max(1.0, prediction - mae), 1),
            "high": round(prediction + mae, 1),
        },
        model_version=model_meta.get("version", "1.0.0"),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8003, reload=True)