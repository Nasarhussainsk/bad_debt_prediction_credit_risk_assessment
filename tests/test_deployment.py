import pandas as pd

from src.config import (
    RAW_INPUT_COLUMNS, ORDINAL_MAPPINGS, NOMINAL_COLUMNS,
    CATEGORY_FEATURE_MAPS, EXPECTED_FEATURE_COLUMNS,
    SELECTED_MODEL_FEATURES, MODEL,
)
from src.preprocessing import preprocess_agency_data
from src.prediction import predict_dataframe


def build_synthetic_record():
    """Create a structurally valid fake record; it contains no real customer data."""
    record = {column: 100 for column in RAW_INPUT_COLUMNS}

    for column, mapping in ORDINAL_MAPPINGS.items():
        record[column] = next(iter(mapping.keys()))

    for column in NOMINAL_COLUMNS:
        record[column] = next(iter(CATEGORY_FEATURE_MAPS[column].keys()))

    record["RISK_SCORE"] = 300.0
    record["NO_SCORE"] = 500.0
    record["NO_SCORE_CR21"] = 480.0
    record["RISK_RELATIVE_CR21"] = 10.0
    record["EMPLOYED_NO_MTHS"] = 24.0
    record["NO_ADDRESS_AT_MONTHS"] = 12.0
    return record


def test_preprocessing_schema():
    frame = pd.DataFrame([build_synthetic_record()])
    processed = preprocess_agency_data(frame)
    assert processed.shape == (1, 193)
    assert list(processed.columns) == list(EXPECTED_FEATURE_COLUMNS)
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in processed.dtypes)


def test_model_prediction_runs():
    frame = pd.DataFrame([build_synthetic_record()])
    processed = preprocess_agency_data(frame)
    model_input = processed.loc[:, SELECTED_MODEL_FEATURES]
    probabilities = MODEL.predict_proba(model_input)
    assert probabilities.shape == (1, 2)
    assert abs(float(probabilities[0].sum()) - 1.0) < 1e-6


def test_end_to_end_output():
    frame = pd.DataFrame([build_synthetic_record()])
    frame["Customer"] = "SYNTHETIC-001"
    result = predict_dataframe(frame)
    assert len(result) == 1
    assert result.loc[0, "Customer"] == "SYNTHETIC-001"
    assert result.loc[0, "Predicted_Outcome"] in {"Good Debt", "Bad Debt"}
