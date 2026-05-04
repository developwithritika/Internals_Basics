import json
import sys
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METADATA_PATH = ROOT / "models" / "best_model_metadata.json"
RESULTS_DIR = ROOT / "results"
FEATURE_COLUMNS = [
    "txn_amount",
    "merchant_risk_score",
    "is_international",
    "gateway_load",
]
TEST_INPUT = {
    "txn_amount": 61668.0,
    "merchant_risk_score": 0.6,
    "is_international": 0,
    "gateway_load": 0.5,
}


class TransactionFeatures(BaseModel):
    txn_amount: float = Field(..., ge=100, le=100000)
    merchant_risk_score: float = Field(..., ge=0.1, le=1.0)
    is_international: Literal[0, 1]
    gateway_load: float = Field(..., ge=0.1, le=1.0)


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {"model_name": "unavailable", "version": "1.0"}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run src/train.py before starting the API.")
    return joblib.load(MODEL_PATH)


metadata = load_metadata()
model = load_model()
app = FastAPI(title="PayFlow Processing Time Predictor", version="1.0")


@app.get("/health")
def health():
    return {
        "status": "running",
        "model": metadata["model_name"],
        "version": metadata.get("version", "1.0"),
    }


@app.post("/infer")
def infer(features: TransactionFeatures):
    row = pd.DataFrame([features.model_dump()], columns=FEATURE_COLUMNS)
    prediction = float(np.asarray(model.predict(row))[0])
    return {"prediction": prediction}


def write_step2_result() -> None:
    validated = TransactionFeatures(**TEST_INPUT)
    prediction = infer(validated)["prediction"]
    payload = {
        "health_endpoint": "/health",
        "predict_endpoint": "/infer",
        "port": 9000,
        "health_response": health(),
        "test_input": TEST_INPUT,
        "prediction": prediction,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "step2_s4.json").write_text(
        json.dumps(payload, indent=4),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=4))


if __name__ == "__main__":
    if "--write-result" in sys.argv:
        write_step2_result()
    else:
        uvicorn.run("src.api:app", host="0.0.0.0", port=9000, reload=False)
