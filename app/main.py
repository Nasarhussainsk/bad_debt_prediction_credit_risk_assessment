
from typing import Any
import math

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    MODEL_NAME,
    CLASSIFICATION_THRESHOLD,
    RISK_THRESHOLDS,
    RAW_INPUT_COLUMNS,
)
from src.prediction import (
    predict_dataframe,
    predict_customer_dataframe,
)


app = FastAPI(
    title="Bad Debt Prediction API",
    version="1.1.0",
    description=(
        "Screening-support API using the validated CatBoost Top70 model. "
        "It does not make automated credit approval decisions."
    ),
)


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        min_length=1,
        description="Customer records containing all 90 raw predictor columns.",
    )


class CustomerPredictionRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    records: list[dict[str, Any]] = Field(min_length=1)


def clean_output(output_frame):
    """Replace non-finite and missing values before JSON serialization."""

    output_frame = output_frame.astype(object).where(
        pd.notna(output_frame), None
    )

    output_frame = output_frame.apply(
        lambda column: column.map(
            lambda value: None
            if isinstance(value, float) and not math.isfinite(value)
            else value
        )
    )

    return output_frame


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "required_raw_columns": len(RAW_INPUT_COLUMNS),
    }


@app.get("/model-info")
def model_info():
    return {
        "model": MODEL_NAME,
        "raw_input_columns": len(RAW_INPUT_COLUMNS),
        "engineered_features": 193,
        "selected_model_features": 70,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "risk_thresholds": RISK_THRESHOLDS,
        "prediction_modes": ["bulk", "individual"],
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    """Predict all customer records in bulk."""

    try:
        input_frame = pd.DataFrame(request.records)
        output_frame = predict_dataframe(input_frame)
        output_frame = clean_output(output_frame)

        return {
            "model": MODEL_NAME,
            "prediction_mode": "bulk",
            "record_count": len(output_frame),
            "results": output_frame.to_dict(orient="records"),
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check server logs for technical details.",
        ) from error


@app.post("/predict-customer")
def predict_customer(request: CustomerPredictionRequest):
    """Find and predict one customer using Customer ID."""

    try:
        input_frame = pd.DataFrame(request.records)

        output_frame = predict_customer_dataframe(
            input_frame,
            request.customer_id,
        )

        output_frame = clean_output(output_frame)

        return {
            "model": MODEL_NAME,
            "prediction_mode": "individual",
            "customer_id": request.customer_id,
            "result": output_frame.iloc[0].to_dict(),
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check server logs for technical details.",
        ) from error

