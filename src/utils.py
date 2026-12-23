from pathlib import Path
import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def read_agency_file(uploaded_file):
    filename = getattr(uploaded_file, "name", "")
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Upload a CSV or Excel file (.csv, .xlsx, .xls).")

    if extension == ".csv":
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)


def make_input_template(raw_input_columns):
    return pd.DataFrame(columns=raw_input_columns)
