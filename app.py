"""Step 4: serve the production model as a REST API.

Run locally:   uvicorn app:app --port 8000      (from inside the serve/ folder)
Try it:        open http://localhost:8000/docs  and use "Try it out" on /predict
"""
import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Late delivery predictor",
              description="Model trained, checked and deployed automatically by the MLOps pipeline.")
model = joblib.load("model.joblib")  # exported by evaluate.py

MODEL_INFO = {}
if os.path.exists("model_info.json"):
    with open("model_info.json") as f:
        MODEL_INFO = json.load(f)


class Order(BaseModel):
    distance_km: float = Field(examples=[6.5])
    is_raining: int = Field(ge=0, le=1, examples=[1])
    orders_in_queue: int = Field(ge=0, examples=[8])
    hour: int = Field(ge=0, le=23, examples=[20])


@app.get("/")
def home() -> dict:
    return {
        "service": "Late delivery predictor",
        "model": MODEL_INFO or "local build",
        "try_it": "/docs",
        "drift_report": "/drift-report",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    return MODEL_INFO


@app.get("/drift-report")
def drift_report():
    if not os.path.exists("drift_report.html"):
        raise HTTPException(404, "No drift report in this build")
    return FileResponse("drift_report.html", media_type="text/html")


@app.post("/predict")
def predict(order: Order) -> dict:
    row = pd.DataFrame([order.model_dump()])
    probability = float(model.predict_proba(row)[0][1])
    return {
        "late": probability >= 0.5,
        "probability_late": round(probability, 3),
        "model_version": MODEL_INFO.get("model_version"),
    }
