import pandas as pd

from src.config import (
    RAW_INPUT_COLUMNS,
    NOMINAL_COLUMNS,
    ORDINAL_MAPPINGS,
    EXPECTED_FEATURE_COLUMNS,
)
from src.feature_engineering import (
    normalize_raw_numeric_columns,
    create_engineered_features,
)
from src.encoding import apply_ordinal_encoding, assemble_feature_matrix


def preprocess_agency_data(raw_data):
    """
    Transform agency records into the exact 193-column model matrix.
    Extra columns (for example Customer) are ignored; all 90 raw predictors
    used by the original notebook are required.
    """
    if not isinstance(raw_data, pd.DataFrame):
        raise TypeError("raw_data must be a pandas DataFrame.")

    missing_columns = [
        column for column in RAW_INPUT_COLUMNS
        if column not in raw_data.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Input file is missing {len(missing_columns)} required columns: "
            f"{missing_columns}"
        )

    raw = raw_data.loc[:, RAW_INPUT_COLUMNS].copy()
    raw = normalize_raw_numeric_columns(
        raw, RAW_INPUT_COLUMNS, NOMINAL_COLUMNS, ORDINAL_MAPPINGS
    )

    engineered = create_engineered_features(raw)
    ordinal_encoded = apply_ordinal_encoding(engineered)
    feature_matrix = assemble_feature_matrix(ordinal_encoded, raw)

    if list(feature_matrix.columns) != list(EXPECTED_FEATURE_COLUMNS):
        raise RuntimeError("Preprocessing did not produce the expected feature schema.")

    if feature_matrix.shape[1] != 193:
        raise RuntimeError(
            f"Expected 193 features, produced {feature_matrix.shape[1]}."
        )

    return feature_matrix
