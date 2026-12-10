from functools import lru_cache

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from models import PlantInputFeatures
from persistence import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_RUN_NAME,
    DEFAULT_TRACKING_URI,
    MODEL_ARTIFACT_NAME,
)

app = FastAPI(title="Iris prediction API")


class HealthResponse(BaseModel):
    status: str


class PredictionResponse(BaseModel):
    species: str


@lru_cache
def _load_classifier():
    mlflow.set_tracking_uri(DEFAULT_TRACKING_URI)

    runs = mlflow.search_runs(
        experiment_names=[DEFAULT_EXPERIMENT_NAME],
        filter_string=f"tags.`mlflow.runName` = '{DEFAULT_RUN_NAME}'",
        output_format="list",
    )

    if not runs:
        raise RuntimeError(
            f"no hay ningún run '{DEFAULT_RUN_NAME}' en el experimento "
            f"'{DEFAULT_EXPERIMENT_NAME}'"
        )

    return mlflow.sklearn.load_model(
        f"runs:/{runs[0].info.run_id}/{MODEL_ARTIFACT_NAME}"
    )


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/predict")
def predict(features: PlantInputFeatures) -> PredictionResponse:
    try:
        classifier = _load_classifier()
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    predictions = classifier.predict(pd.DataFrame([features.model_dump()]))

    return PredictionResponse(species=str(predictions[0]))
