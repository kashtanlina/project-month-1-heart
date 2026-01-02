# Heart Attack Risk Prediction (Project Month M1)

This repository contains:
- an ML model for heart attack risk classification
- a small Python library (OOP) for preprocessing + prediction
- a FastAPI service to generate predictions for a CSV test file

## Data
- `heart_train.csv` — training data (includes target column: `Heart Attack Risk (Binary)`)
- `heart_test.csv` — test data (no target)

The `prediction` in output is the **probability of high risk (class = 1)**.

## Project structure
- `notebooks/EDA_and_training.ipynb` — EDA, experiments and conclusions
- `src/` — application code (OOP modules)
- `train.py` — trains CatBoost model and saves it to `artifacts/model.joblib`
- `predict.py` — generates `predictions.csv` from a test CSV
- `app.py` — FastAPI service

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Train the model
Put training file into `data/heart_train.csv` (or set `TRAIN_PATH`), then:
```bash
python train.py
```

This will create `artifacts/model.joblib`.

## Generate predictions (CSV)
```bash
python predict.py --csv data/heart_test.csv --out predictions.csv
```

The output file will have exactly two columns:
- `id`
- `prediction`

## Run API
```bash
uvicorn app:app --reload
```

Then:
- `GET /health`
- `POST /predict` with JSON:
```json
{"csv_path": "data/heart_test.csv", "output_path": "predictions.csv"}
```
