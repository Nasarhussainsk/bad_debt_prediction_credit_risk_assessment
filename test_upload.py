
import pandas as pd

from src.config import RAW_INPUT_COLUMNS
from src.preprocessing import preprocess_agency_data

file_path = r"C:\Users\Nasar Hussain\Downloads\bad_debt_prediction_deployment\data\Data_imp.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("NEW DATASET VALIDATION")
print("=" * 60)

missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]

print("Dataset shape:", df.shape)
print("Required columns:", len(RAW_INPUT_COLUMNS))
print("Missing columns:", missing)
print("Duplicate column names:", df.columns[df.columns.duplicated()].tolist())

print("\nBUREAU_ENQUIRIES_12_MONTHS values:")
print(df["BUREAU_ENQUIRIES_12_MONTHS"].value_counts(dropna=False).head(15))

print("\nPREPROCESSING TEST")

try:
    processed = preprocess_agency_data(df)
    print("SUCCESS")
    print("Processed shape:", processed.shape)
except Exception as error:
    print("FAILED")
    print(type(error).__name__, str(error))


from src.prediction import predict_dataframe

prediction_results = predict_dataframe(df.drop(columns=["OUTCOME"], errors="ignore"))

print("\nPREDICTION TEST")
print("Prediction shape:", prediction_results.shape)
print("\nPredicted outcomes:")
print(prediction_results["Predicted_Outcome"].value_counts())
print("\nRisk categories:")
print(prediction_results["Risk_Category"].value_counts())

print("\nFIRST 5 PREDICTIONS")
print(prediction_results.head())