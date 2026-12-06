
#!/usr/bin/env python3

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

DATASET_PATH = Path(
    os.getenv("MONETA_DATASET", "moneta_training_dataset.csv")
)

FEATURE_PATH = Path(
    os.getenv(
        "MONETA_FEATURES",
        "feature_selection_output/selected_features.json"
    )
)

CONTAMINATION = 0.05
N_ESTIMATORS = 200
RANDOM_STATE = 42


models = {}
features_by_job = {}



class DetectionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        min_length=1,
        description="Daftar data monitoring yang akan dianalisis."
    )


def initialize_models():

    global models, features_by_job

    if not DATASET_PATH.exists():
        raise RuntimeError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    if not FEATURE_PATH.exists():
        raise RuntimeError(
            f"File seleksi fitur tidak ditemukan: {FEATURE_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    config = json.loads(
        FEATURE_PATH.read_text(encoding="utf-8")
    )

    features_by_job = config["features_by_job"]

    models.clear()

    for job, group in df.groupby("job"):

        job_key = str(job)

        selected_features = features_by_job.get(
            job_key, []
        )

        selected_features = [
            f for f in selected_features
            if "http_status" not in f.lower()
        ]

        if not selected_features:
            print(f"[WARNING] Tidak ada fitur untuk {job_key}")
            continue

        missing = [
            f for f in selected_features
            if f not in group.columns
        ]

        if missing:
            raise RuntimeError(
                f"Fitur tidak ditemukan pada {job_key}: {missing}"
            )

        X_train = group[selected_features].apply(
            pd.to_numeric,
            errors="coerce"
        )

        pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                RobustScaler()
            ),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=N_ESTIMATORS,
                    contamination=CONTAMINATION,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ])

        pipeline.fit(X_train)

        models[job_key] = pipeline

        print(
            f"[MODEL LOADED] {job_key} | "
            f"{len(selected_features)} features | "
            f"{len(group)} training records"
        )

    if not models:
        raise RuntimeError(
            "Tidak ada model yang berhasil dilatih."
        )



@asynccontextmanager
async def lifespan(app: FastAPI):

    print("[MONETA] Initializing AI service...")

    initialize_models()

    print("[MONETA] AI service ready.")

    yield

    models.clear()
    features_by_job.clear()

    print("[MONETA] AI service stopped.")



app = FastAPI(
    title="MONETA AI Service",
    description="Network anomaly detection using Isolation Forest",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "ai-service",
        "loaded_models": list(models.keys())
    }


@app.post("/detect_anomaly")
def detect_anomaly(request: DetectionRequest):

    if not models:
        raise HTTPException(
            status_code=503,
            detail="AI models are not initialized."
        )

    df = pd.DataFrame(request.records)

    if "job" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="Missing required field: job"
        )
    results = []

    for job, group in df.groupby("job"):
        if job not in models:
            continue

        model_data = models[job]
        features = model_data["features"]

        X = group.reindex(columns=features)

        predictions = model_data["pipeline"].predict(X)
        scores = model_data["pipeline"].decision_function(X)

        for position, (idx, row) in enumerate(group.iterrows()):
            prediction = int(predictions[position])

            results.append({
                "index": int(idx),
                "job": job,
                "instance": row.get("instance"),
                "timestamp": row.get("timestamp_wib"),
                "prediction": "anomaly" if prediction == -1 else "normal",
                "if_prediction": 1 if prediction == -1 else 0,
                "anomaly_score": float(scores[position]),
                "features": {
                    feature: (
                        float(row[feature])
                        if pd.notna(row.get(feature))
                        else None
                    )
                    for feature in features
                }
            })

    anomalies = [
        item for item in results
        if item["if_prediction"] == 1
    ]

    return {
        "total_records": len(results),
        "total_anomalies": len(anomalies),
        "total_normal": len(results) - len(anomalies),
        "anomalies": anomalies
    }
