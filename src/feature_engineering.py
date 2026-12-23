import numpy as np
import pandas as pd

from src.config import CANDIDATE_CODES, RISK_SCORE_BINS


def normalize_raw_numeric_columns(raw_data, raw_input_columns, nominal_columns, ordinal_mappings):
    """Convert numeric source fields safely while preserving categorical source values."""
    data = raw_data.copy()
    categorical_columns = set(nominal_columns) | set(ordinal_mappings.keys())

    for column in raw_input_columns:
        if column not in categorical_columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    return data


def create_engineered_features(raw_data):
    """Recreate the feature-engineering logic validated in the source notebook."""
    data = raw_data.copy()

    data["CR21_CANDIDATE_CODE_FLAG"] = (
        data["NO_SCORE_CR21"].isin(CANDIDATE_CODES).astype(int)
    )
    data["RISK_RELATIVE_NEGATIVE_FLAG"] = (
        data["RISK_RELATIVE_CR21"].lt(0).astype(int)
    )
    data["NO_SCORE_CR21_OTHER_NEGATIVE_FLAG"] = (
        data["NO_SCORE_CR21"].lt(0)
        & ~data["NO_SCORE_CR21"].isin(CANDIDATE_CODES)
    ).astype(int)
    data["NO_SCORE_OTHER_NEGATIVE_FLAG"] = (
        data["NO_SCORE"].lt(0)
        & ~data["NO_SCORE"].isin(CANDIDATE_CODES)
    ).astype(int)

    data["NO_SCORE_CHANGE"] = (
        data["NO_SCORE"] - data["NO_SCORE_CR21"]
    ).mask(
        data["NO_SCORE"].isin(CANDIDATE_CODES)
        | data["NO_SCORE_CR21"].isin(CANDIDATE_CODES)
    )
    data["NO_SCORE_CHANGE_ABS"] = data["NO_SCORE_CHANGE"].abs()
    data["SCORE_CHANGE_MAGNITUDE"] = pd.cut(
        data["NO_SCORE_CHANGE_ABS"],
        bins=[-np.inf, 0, 25, 50, np.inf],
        labels=["No_Change", "Small", "Moderate", "Large"],
    )

    missing_groups = {
        "EMPLOYMENT_MISSING_FLAG": [
            "EMPLOYED_TYPE", "EMPLOYED_STATUS", "EMPLOYED_NO_MTHS"
        ],
        "CR22_SCORE_MISSING_FLAG": [
            "SCORE_INDICATOR_CR22", "SCORE_CR22", "SCORE_BAND_CR22"
        ],
        "CR21_SCORE_RISK_MISSING_FLAG": [
            "SCORECARD_CR21", "NO_SCORE_CR21", "RISK_RELATIVE_CR21"
        ],
    }
    for flag_name, source_columns in missing_groups.items():
        data[flag_name] = data[source_columns].isna().any(axis=1).astype(int)

    individual_missing_flags = {
        "DOC_TYPE_MISSING_FLAG": "DOC_TYPE",
        "VISA_TYPE_MISSING_FLAG": "VISA_TYPE",
        "CD_STS_RESIDENTIAL_y_MISSING_FLAG": "CD_STS_RESIDENTIAL_y",
        "NO_ADDRESS_AT_MONTHS_MISSING_FLAG": "NO_ADDRESS_AT_MONTHS",
    }
    for flag_name, source_column in individual_missing_flags.items():
        data[flag_name] = data[source_column].isna().astype(int)

    data["RISK_SCORE_GROUP"] = pd.cut(
        data["RISK_SCORE"], bins=RISK_SCORE_BINS
    )

    # These two source columns are retained as binary indicators in the
    # numeric matrix; their one-hot features are built from original values.
    data["NO_STATUS_VCR183"] = raw_data["NO_STATUS_VCR183"].eq("-").astype(float)
    data["CD_STS_VCR184"] = raw_data["CD_STS_VCR184"].eq("-").astype(float)

    return data
