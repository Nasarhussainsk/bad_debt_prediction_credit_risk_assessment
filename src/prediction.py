
import pandas as pd

from src.config import MODEL, SELECTED_MODEL_FEATURES, MODEL_NAME
from src.preprocessing import preprocess_agency_data
from src.risk_assessment import build_prediction_result


def predict_dataframe(raw_data):
    """Preprocess and predict one or more agency customer records."""

    feature_matrix = preprocess_agency_data(raw_data)
    model_input = feature_matrix.loc[:, SELECTED_MODEL_FEATURES]

    probabilities = MODEL.predict_proba(model_input)[:, 1]

    results = []

    for row_position, bad_probability in enumerate(probabilities):
        result = build_prediction_result(bad_probability)
        result["Record_Number"] = row_position + 1

        if "Customer ID" in raw_data.columns:
            customer_value = raw_data.iloc[row_position]["Customer ID"]
            result["Customer ID"] = (
                None if pd.isna(customer_value) else str(customer_value)
            )

        elif "Customer" in raw_data.columns:
            customer_value = raw_data.iloc[row_position]["Customer"]
            result["Customer"] = (
                None if pd.isna(customer_value) else str(customer_value)
            )

        results.append(result)

    output = pd.DataFrame(results)

    preferred_columns = [
        "Record_Number",
        "Customer ID",
        "Customer",
        "Predicted_Outcome",
        "Bad_Debt_Probability",
        "Good_Debt_Probability",
        "Confidence_Score",
        "Risk_Category",
        "Recommended_Action",
    ]

    output = output[
        [column for column in preferred_columns if column in output.columns]
    ]

    output.attrs["model_name"] = MODEL_NAME

    return output


def predict_customer_dataframe(raw_data, customer_id):
    """Find and predict an individual customer using Customer ID."""

    if "Customer ID" not in raw_data.columns:
        raise ValueError("CSV must contain a 'Customer ID' column.")

    if pd.isna(customer_id) or not str(customer_id).strip():
        raise ValueError("A valid Customer ID must be provided.")

    customer_id = str(customer_id).strip()

    matching_records = raw_data[
        raw_data["Customer ID"].astype("string").str.strip() == customer_id
    ]

    if matching_records.empty:
        raise ValueError(f"Customer ID '{customer_id}' was not found.")

    if len(matching_records) > 1:
        raise ValueError(
            f"Customer ID '{customer_id}' appears more than once. "
            "Please ensure Customer IDs are unique."
        )

    return predict_dataframe(matching_records)

