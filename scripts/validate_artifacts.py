from src.config import (
    MODEL_NAME, RAW_INPUT_COLUMNS, EXPECTED_FEATURE_COLUMNS,
    SELECTED_MODEL_FEATURES, MODEL,
)

print("Deployment artifact validation")
print("-------------------------------")
print("Model:", MODEL_NAME)
print("Raw input columns:", len(RAW_INPUT_COLUMNS))
print("Engineered features:", len(EXPECTED_FEATURE_COLUMNS))
print("Selected model features:", len(SELECTED_MODEL_FEATURES))
print("Model feature order matches:", list(MODEL.feature_names_) == list(SELECTED_MODEL_FEATURES))
print("Artifacts loaded successfully.")
