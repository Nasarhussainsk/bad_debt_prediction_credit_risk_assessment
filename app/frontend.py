
import sys
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_INPUT_COLUMNS,
    MODEL_NAME,
    CLASSIFICATION_THRESHOLD,
)

from src.utils import (
    read_agency_file,
    make_input_template,
)

st.set_page_config(
    page_title="Bad Debt Prediction",
    page_icon="📊",
    layout="wide",
)

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

BATCH_SIZE = 2000
API_TIMEOUT = 300


# --------------------------------------------------
# 2. APPLICATION HEADER
# --------------------------------------------------

st.title("Bad Debt Prediction")

st.caption(
    f"Model: {MODEL_NAME} | "
    f"Classification threshold: {CLASSIFICATION_THRESHOLD:.2f}"
)


# --------------------------------------------------
# 3. PASSWORD PROTECTION
# --------------------------------------------------

# Local testing: password disabled.
# Railway deployment: password protection enabled.

if os.getenv("RAILWAY_ENVIRONMENT"):

    app_password = os.getenv("APP_PASSWORD", "")

    entered_password = st.text_input(
        "Application password",
        type="password",
    )

    if not app_password or entered_password != app_password:
        st.warning("Enter the correct application password.")
        st.stop()

else:
    st.info("Local development mode: password protection disabled.")


# --------------------------------------------------
# 4. SESSION STATE INITIALIZATION
# --------------------------------------------------

if "bulk_results" not in st.session_state:
    st.session_state["bulk_results"] = None

if "individual_result" not in st.session_state:
    st.session_state["individual_result"] = None


# --------------------------------------------------
# 5. INPUT TEMPLATE
# --------------------------------------------------

with st.expander("Input format and template"):

    st.write(
        f"Required predictor columns: "
        f"**{len(RAW_INPUT_COLUMNS)}**"
    )

    template = make_input_template(RAW_INPUT_COLUMNS)

    st.download_button(
        label="Download blank CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="bad_debt_input_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.caption(
        "Upload a CSV or Excel file containing all required "
        "predictor columns. Customer ID is optional."
    )


# --------------------------------------------------
# 6. HELPER FUNCTIONS
# --------------------------------------------------

def convert_to_safe_records(dataframe):
    """Convert dataframe rows into JSON-safe dictionaries."""

    safe_records = []

    for record in dataframe.to_dict(orient="records"):

        safe_record = {}

        for key, value in record.items():

            if pd.isna(value):
                safe_record[key] = None

            elif hasattr(value, "item"):
                safe_record[key] = value.item()

            else:
                safe_record[key] = value

        safe_records.append(safe_record)

    return safe_records


def show_customer_result(result):
    """Display an individual customer prediction."""

    st.subheader("Customer Prediction Result")

    metric_columns = st.columns(3)

    metric_columns[0].metric(
        "Predicted Outcome",
        result.get("Predicted_Outcome", "N/A"),
    )

    metric_columns[1].metric(
        "Bad Debt Probability",
        f"{result.get('Bad_Debt_Probability', 0):.2%}",
    )

    metric_columns[2].metric(
        "Confidence Score",
        f"{result.get('Confidence_Score', 0):.2f}%",
    )

    st.divider()

    detail_columns = st.columns(2)

    detail_columns[0].write("**Customer ID**")
    detail_columns[0].write(
        result.get("Customer ID", "N/A")
    )

    detail_columns[0].write("**Good Debt Probability**")
    detail_columns[0].write(
        f"{result.get('Good_Debt_Probability', 0):.2%}"
    )

    detail_columns[1].write("**Risk Category**")
    detail_columns[1].write(
        result.get("Risk_Category", "N/A")
    )

    detail_columns[1].write("**Recommended Action**")
    detail_columns[1].write(
        result.get("Recommended_Action", "N/A")
    )

    st.caption(
        "Confidence score represents the model probability "
        "of the predicted class. It is not calibrated certainty."
    )


def call_prediction_api(records):
    """Send one batch to the FastAPI prediction endpoint."""

    response = requests.post(
        f"{API_URL}/predict",
        json={"records": records},
        timeout=API_TIMEOUT,
    )

    if not response.ok:

        try:
            error_detail = response.json().get(
                "detail",
                response.text,
            )

        except ValueError:
            error_detail = response.text

        raise RuntimeError(
            f"API returned HTTP {response.status_code}: "
            f"{error_detail}"
        )

    payload = response.json()

    if "results" not in payload:
        raise RuntimeError(
            "Prediction API response does not contain results."
        )

    return payload


# --------------------------------------------------
# 7. FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload agency customer database",
    type=["csv", "xlsx", "xls"],
)


# --------------------------------------------------
# 8. PROCESS UPLOADED DATABASE
# --------------------------------------------------

if uploaded_file is not None:

    try:

        input_data = read_agency_file(uploaded_file)

        missing_columns = [
            column
            for column in RAW_INPUT_COLUMNS
            if column not in input_data.columns
        ]

        duplicate_columns = (
            input_data.columns[
                input_data.columns.duplicated()
            ].tolist()
        )

        st.subheader("Uploaded Database")

        metric_columns = st.columns(3)

        metric_columns[0].metric(
            "Total Customers",
            f"{len(input_data):,}",
        )

        metric_columns[1].metric(
            "Total Columns",
            len(input_data.columns),
        )

        metric_columns[2].metric(
            "Required Predictor Columns",
            len(RAW_INPUT_COLUMNS),
        )

        if missing_columns:

            st.error(
                f"Missing {len(missing_columns)} required columns: "
                f"{missing_columns}"
            )

            st.stop()

        if duplicate_columns:

            st.error(
                f"Duplicate column names detected: "
                f"{duplicate_columns}"
            )

            st.stop()

        if input_data.empty:

            st.error(
                "The uploaded file contains no customer records."
            )

            st.stop()

        st.success(
            "Customer database uploaded successfully."
        )

        with st.expander("Preview customer data"):

            st.dataframe(
                input_data.head(10),
                use_container_width=True,
            )

        st.divider()

        # --------------------------------------------------
        # 9. PREDICTION MODE
        # --------------------------------------------------

        st.subheader("Prediction Options")

        prediction_mode = st.radio(
            "Choose prediction mode",
            [
                "Bulk Prediction",
                "Individual Customer Prediction",
            ],
            horizontal=True,
        )

        # --------------------------------------------------
        # 10. BULK PREDICTION
        # --------------------------------------------------

        if prediction_mode == "Bulk Prediction":

            st.write(
                "Generate predictions for all customers "
                "in the uploaded database."
            )

            if st.button(
                "Run Bulk Prediction",
                type="primary",
                use_container_width=True,
            ):

                st.session_state["bulk_results"] = None

                total_records = len(input_data)

                # Keep only model inputs and optional identifier.
                prediction_columns = list(RAW_INPUT_COLUMNS)

                for identifier_column in [
                    "Customer ID",
                    "Customer",
                ]:

                    if identifier_column in input_data.columns:

                        if identifier_column not in prediction_columns:
                            prediction_columns.append(
                                identifier_column
                            )

                prediction_data = input_data.loc[
                    :, prediction_columns
                ]

                total_batches = (
                    total_records + BATCH_SIZE - 1
                ) // BATCH_SIZE

                progress_bar = st.progress(0.0)
                progress_text = st.empty()

                results_batches = []
                failed = False

                # Process the database in batches.
                for batch_number, start_index in enumerate(
                    range(0, total_records, BATCH_SIZE),
                    start=1,
                ):

                    end_index = min(
                        start_index + BATCH_SIZE,
                        total_records,
                    )

                    batch_data = prediction_data.iloc[
                        start_index:end_index
                    ]

                    try:

                        safe_records = convert_to_safe_records(
                            batch_data
                        )

                        payload = call_prediction_api(
                            safe_records
                        )

                        batch_results = pd.DataFrame(
                            payload["results"]
                        )

                        if len(batch_results) != len(batch_data):

                            raise RuntimeError(
                                "The API returned an unexpected "
                                "number of predictions."
                            )

                        # Maintain original record numbering.
                        batch_results["Record_Number"] = range(
                            start_index + 1,
                            end_index + 1,
                        )

                        results_batches.append(batch_results)

                        completed_records = end_index

                        progress_bar.progress(
                            completed_records / total_records
                        )

                        progress_text.info(
                            f"Processing batch {batch_number:,} "
                            f"of {total_batches:,} | "
                            f"{completed_records:,} / "
                            f"{total_records:,} customers completed"
                        )

                    except requests.RequestException as error:

                        st.error(
                            f"Connection failed during batch "
                            f"{batch_number}: {error}"
                        )

                        failed = True
                        break

                    except Exception as error:

                        st.error(
                            f"Batch {batch_number} failed. "
                            f"Records {start_index + 1:,}–"
                            f"{end_index:,}. "
                            f"Reason: {error}"
                        )

                        failed = True
                        break

                # Save results only if every batch succeeds.
                if not failed and results_batches:

                    results = pd.concat(
                        results_batches,
                        ignore_index=True,
                    )

                    if len(results) != total_records:

                        st.error(
                            "Final result count does not match "
                            "the uploaded customer count."
                        )

                    else:

                        st.session_state["bulk_results"] = results

                        progress_bar.progress(1.0)

                        progress_text.success(
                            f"All {total_records:,} "
                            "customer predictions completed!"
                        )

                        st.success(
                            f"Successfully generated "
                            f"{len(results):,} predictions."
                        )

            # Display completed results.
            if st.session_state["bulk_results"] is not None:

                results = st.session_state["bulk_results"]

                st.subheader("Bulk Prediction Summary")

                metric_columns = st.columns(3)

                metric_columns[0].metric(
                    "High-Risk Customers",
                    int(
                        (results["Risk_Category"] == "High").sum()
                    ),
                )

                metric_columns[1].metric(
                    "Predicted Bad Debt",
                    int(
                        (
                            results["Predicted_Outcome"]
                            == "Bad Debt"
                        ).sum()
                    ),
                )

                metric_columns[2].metric(
                    "Predicted Good Debt",
                    int(
                        (
                            results["Predicted_Outcome"]
                            == "Good Debt"
                        ).sum()
                    ),
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True,
                )

                st.download_button(
                    label="Download Bulk Prediction Report",
                    data=results.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="bad_debt_bulk_predictions.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )

        # --------------------------------------------------
        # 11. INDIVIDUAL CUSTOMER PREDICTION
        # --------------------------------------------------

        elif prediction_mode == "Individual Customer Prediction":

            st.write(
                "Search for a customer using Customer ID "
                "and generate an individual prediction."
            )

            if "Customer ID" not in input_data.columns:

                st.error(
                    "Your uploaded file must contain a "
                    "'Customer ID' column."
                )

            else:

                customer_ids = (
                    input_data["Customer ID"]
                    .dropna()
                    .astype(str)
                    .str.strip()
                )

                customer_ids = customer_ids[
                    customer_ids != ""
                ].unique().tolist()

                if not customer_ids:

                    st.warning(
                        "No valid Customer IDs were found."
                    )

                else:

                    selected_customer_id = st.selectbox(
                        "Select Customer ID",
                        options=customer_ids,
                    )

                    if st.button(
                        "Predict Selected Customer",
                        type="primary",
                        use_container_width=True,
                    ):

                        selected_record = input_data[
                            input_data["Customer ID"]
                            .astype("string")
                            .str.strip()
                            == selected_customer_id
                        ]

                        if len(selected_record) != 1:

                            st.error(
                                "Customer ID must be unique. "
                                "Please correct duplicate IDs."
                            )

                        else:

                            safe_records = convert_to_safe_records(
                                selected_record
                            )

                            request_payload = {
                                "customer_id": selected_customer_id,
                                "records": safe_records,
                            }

                            try:

                                with st.spinner(
                                    "Generating individual prediction..."
                                ):

                                    response = requests.post(
                                        f"{API_URL}/predict-customer",
                                        json=request_payload,
                                        timeout=API_TIMEOUT,
                                    )

                                if response.ok:

                                    payload = response.json()

                                    result = payload["result"]

                                    st.session_state[
                                        "individual_result"
                                    ] = result

                                    st.success(
                                        "Individual prediction completed."
                                    )

                                else:

                                    try:

                                        error_detail = response.json().get(
                                            "detail",
                                            response.text,
                                        )

                                    except ValueError:

                                        error_detail = response.text

                                    st.error(
                                        f"Prediction API error: "
                                        f"{error_detail}"
                                    )

                            except requests.RequestException as error:

                                st.error(
                                    f"Could not connect to prediction API: "
                                    f"{error}"
                                )

                    if (
                        st.session_state["individual_result"]
                        is not None
                    ):

                        result = st.session_state[
                            "individual_result"
                        ]

                        if (
                            result.get("Customer ID")
                            == selected_customer_id
                        ):

                            show_customer_result(result)

                            individual_report = pd.DataFrame(
                                [result]
                            )

                            st.download_button(
                                label="Download Individual Prediction Report",
                                data=individual_report.to_csv(
                                    index=False
                                ).encode("utf-8"),
                                file_name=(
                                    f"bad_debt_prediction_"
                                    f"{selected_customer_id}.csv"
                                ),
                                mime="text/csv",
                                use_container_width=True,
                            )

    except Exception as error:

        st.error(
            f"Could not process uploaded file: "
            f"{type(error).__name__}: {error}"
        )


# --------------------------------------------------
# 12. DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    "Decision-support only. Probability scores are model outputs, "
    "not guarantees or calibrated certainty. Use human review and "
    "applicable lending policies. Do not use this application as "
    "the sole basis for credit approval or rejection."
)
