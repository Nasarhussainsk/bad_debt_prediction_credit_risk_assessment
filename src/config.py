from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PREPROCESSING_CONFIG_PATH = ARTIFACTS_DIR / "preprocessing_config.pkl"
MODEL_PACKAGE_PATH = ARTIFACTS_DIR / "catboost_top70_deployment.pkl"

if not PREPROCESSING_CONFIG_PATH.exists():
    raise FileNotFoundError(f"Missing preprocessing config: {PREPROCESSING_CONFIG_PATH}")
if not MODEL_PACKAGE_PATH.exists():
    raise FileNotFoundError(f"Missing model package: {MODEL_PACKAGE_PATH}")

PREPROCESSING_CONFIG = joblib.load(PREPROCESSING_CONFIG_PATH)
MODEL_PACKAGE = joblib.load(MODEL_PACKAGE_PATH)

RAW_INPUT_COLUMNS = PREPROCESSING_CONFIG["raw_input_columns"]
ORDINAL_MAPPINGS = PREPROCESSING_CONFIG["ordinal_mappings"]
NOMINAL_COLUMNS = PREPROCESSING_CONFIG["nominal_cols"]
CATEGORY_FEATURE_MAPS = PREPROCESSING_CONFIG["category_feature_maps"]
EXPECTED_DUMMY_COLUMNS = PREPROCESSING_CONFIG["expected_dummy_columns"]
EXPECTED_FEATURE_COLUMNS = PREPROCESSING_CONFIG["expected_feature_columns"]
SELECTED_MODEL_FEATURES = MODEL_PACKAGE["selected_features"]
CANDIDATE_CODES = PREPROCESSING_CONFIG["candidate_codes"]
RISK_SCORE_BINS = PREPROCESSING_CONFIG["risk_score_bins"]

MODEL = MODEL_PACKAGE["model"]
MODEL_NAME = MODEL_PACKAGE.get("model_name", "CatBoost Top70")
CLASSIFICATION_THRESHOLD = float(MODEL_PACKAGE["threshold"])
RISK_THRESHOLDS = MODEL_PACKAGE.get(
    "risk_thresholds", {"low": 0.30, "medium": 0.60}
)

if len(RAW_INPUT_COLUMNS) != 90:
    raise ValueError(f"Expected 90 raw input columns, found {len(RAW_INPUT_COLUMNS)}")
if len(EXPECTED_FEATURE_COLUMNS) != 193:
    raise ValueError(f"Expected 193 engineered features, found {len(EXPECTED_FEATURE_COLUMNS)}")
if len(SELECTED_MODEL_FEATURES) != 70:
    raise ValueError(f"Expected 70 selected model features, found {len(SELECTED_MODEL_FEATURES)}")
if list(MODEL.feature_names_) != list(SELECTED_MODEL_FEATURES):
    raise ValueError("Model feature order does not match the deployment package.")
