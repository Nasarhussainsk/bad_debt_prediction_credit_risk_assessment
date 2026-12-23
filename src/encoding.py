import pandas as pd

from src.config import (
    ORDINAL_MAPPINGS,
    NOMINAL_COLUMNS,
    CATEGORY_FEATURE_MAPS,
    EXPECTED_DUMMY_COLUMNS,
    EXPECTED_FEATURE_COLUMNS,
)


def apply_ordinal_encoding(processed_data):
    data = processed_data.copy()
    for column_name, mapping in ORDINAL_MAPPINGS.items():
        data[column_name] = data[column_name].map(mapping).astype(float)
    return data


def create_nominal_dummy_features(raw_data):
    dummy_feature_data = {}

    for source_column in NOMINAL_COLUMNS:
        if source_column == "RISK_SCORE_GROUP":
            source_values = pd.cut(
                raw_data["RISK_SCORE"],
                bins=__import__("src.config", fromlist=["RISK_SCORE_BINS"]).RISK_SCORE_BINS,
            ).astype(str)
        else:
            source_values = raw_data[source_column].astype("object")
            source_values = source_values.where(
                source_values.notna(), "Missing"
            ).astype(str)

        mapped_categories = source_values.map(
            CATEGORY_FEATURE_MAPS[source_column]
        )

        for feature_name in EXPECTED_DUMMY_COLUMNS[source_column]:
            dummy_feature_data[feature_name] = (
                mapped_categories.eq(feature_name).astype(float)
            )

    return pd.DataFrame(dummy_feature_data, index=raw_data.index)


def assemble_feature_matrix(processed_data, raw_data):
    retained_binary_columns = ["NO_STATUS_VCR183", "CD_STS_VCR184"]
    columns_to_drop = [
        column for column in NOMINAL_COLUMNS
        if column not in retained_binary_columns
    ]

    data = processed_data.drop(columns=columns_to_drop, errors="ignore")
    dummy_features = create_nominal_dummy_features(raw_data)
    data = pd.concat([data, dummy_features], axis=1)

    # Reindex guarantees exact feature order and creates absent dummies as zero.
    data = data.reindex(columns=EXPECTED_FEATURE_COLUMNS, fill_value=0)

    # The training matrix was numeric. Convert any residual object columns safely.
    for column in data.columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            data[column] = pd.to_numeric(data[column], errors="coerce")

    return data
