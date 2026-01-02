from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from src.service.predictor import PredictorService

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")

app = FastAPI(title="Heart Attack Risk Predictor", version="1.0.0")


class PredictRequest(BaseModel):
    csv_path: str
    output_path: Optional[str] = "predictions.csv"


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model_path": MODEL_PATH}


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    if not os.path.exists(MODEL_PATH):
        return {"error": f"Model file not found at {MODEL_PATH}. Train the model first."}

    service = PredictorService(model_path=MODEL_PATH)
    result = service.predict_from_csv(req.csv_path)
    out_path = service.save_predictions(result, req.output_path)

    # Return a small preview to keep payload light
    preview = result.predictions_df.head(5).to_dict(orient="records")
    return {"output_path": out_path, "preview": preview, "rows": int(result.predictions_df.shape[0])}
