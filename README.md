# Bad Debt Prediction — Deployment Package

This project packages the existing **CatBoost Top70** model and the preprocessing configuration exported from the source notebook. It does not retrain the model and does not require the confidential training datasets.

## Included

- Original `catboost_top70_deployment.pkl` model package.
- Original `preprocessing_config.pkl` feature mappings and schema.
- Modular feature engineering, encoding, preprocessing and prediction code.
- FastAPI prediction backend.
- Streamlit upload-and-results interface.
- Dockerfile and Railway-ready start script.
- Synthetic-data smoke tests (no customer data).

## Model and decision logic

- Model: CatBoost Top70.
- Model input: 70 selected features, in the order stored with the model.
- Preprocessing schema: 90 raw predictor columns → 193 engineered/encoded columns.
- Bad Debt probability: `predict_proba(... )[:, 1]`.
- Classification threshold: 0.70.
- Risk bands: Low < 0.30; Medium 0.30 to < 0.60; High ≥ 0.60.
- Confidence score: probability of the predicted class × 100. This is not a guarantee or a claim of probability calibration.

The application is intended as a screening-support tool. It must not be the sole basis for automated credit approval or rejection.

## 1. Local setup (Windows PowerShell)

Open this project folder in VS Code, then run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run the commands in Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

## 2. Validate the model artifacts

From the project root:

```bash
python scripts/validate_artifacts.py
```

Expected summary:

```text
Model: CatBoost Top70
Raw input columns: 90
Engineered features: 193
Selected model features: 70
Model feature order matches: True
Artifacts loaded successfully.
```

## 3. Run tests

```bash
pytest -q
```

The tests create synthetic records using the saved category mappings. They do not contain or require the original customer dataset. They check the preprocessing schema, CatBoost prediction execution and end-to-end output structure. They are not a substitute for re-running the original notebook's exact train/test matrix comparison, which requires the confidential source data.

## 4. Start the application

For a simple local launch:

```bash
bash start.sh
```

On Windows, use two terminals:

Terminal 1 — API:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Streamlit:

```bash
streamlit run app/frontend.py
```

Open the Streamlit URL printed in the terminal (normally `http://localhost:8501`).

API documentation is available locally at `http://127.0.0.1:8000/docs`.

## 5. Input file requirements

Download the blank CSV template from the app. Populate it with one row per customer and all 90 required raw predictor columns.

- Supported uploads: CSV, XLSX and XLS.
- An optional `Customer` column can identify records in the results.
- The 90 model predictor columns are mandatory.
- Do not upload the target column `OUTCOME`.
- Additional non-feature columns are ignored by preprocessing.
- Unknown nominal categories produce zero values for the known one-hot columns; unknown ordinal categories become missing values, as with mapping-based encoding.

The app returns:
- Predicted outcome (Good Debt / Bad Debt).
- Good Debt probability.
- Bad Debt probability.
- Confidence score for the predicted class.
- Risk category.
- Suggested review action.

## 6. Deploy to Railway using Docker

1. Create a private GitHub repository and upload this project folder. Do not upload confidential source datasets.
2. In Railway, create a new project and deploy from the GitHub repository.
3. Railway will detect the `Dockerfile`.
4. In the service's Variables panel, set:
   - `APP_PASSWORD` = a strong, unique password.
   - Railway supplies `PORT`; the start script reads it automatically.
5. Deploy. Open the generated public domain; Streamlit is the public interface.
6. The FastAPI process listens only on `127.0.0.1:8000` inside the same container. Its endpoints are used by the Streamlit frontend.

Do not expose this app publicly without setting `APP_PASSWORD`. For a production lending workflow, add organization-managed authentication, authorization, audit logging, encryption and a formal model governance process before handling real customer data.

## 7. Important deployment notes

- This package includes the model and feature mapping artifacts, not the original customer dataset.
- Uploaded records are processed in memory by the app; the application code does not write uploaded records to disk.
- Railway/container logs should not be extended to print raw customer records or predictions containing identifiers.
- Keep the model and preprocessing artifacts versioned together.
- Any change to feature engineering, category maps, feature order, threshold or model requires regression validation before release.
- Validate the complete pipeline on representative authorized agency data in the agency's controlled environment before operational use.
- The current confidence score is derived from class probability and is not independently calibrated.
- Human review remains necessary, especially for borderline or high-risk cases.

## Project structure

```text
bad_debt_prediction_deployment/
├── artifacts/
│   ├── catboost_top70_deployment.pkl
│   └── preprocessing_config.pkl
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── frontend.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── feature_engineering.py
│   ├── encoding.py
│   ├── preprocessing.py
│   ├── prediction.py
│   ├── risk_assessment.py
│   └── utils.py
├── tests/
│   └── test_deployment.py
├── scripts/
│   └── validate_artifacts.py
├── data/
│   ├── raw/
│   └── processed/
├── Dockerfile
├── start.sh
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```
