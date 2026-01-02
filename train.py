from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.preprocessing import Preprocessor, DatasetSchema
from src.model.model import HeartRiskModel, ModelConfig
from src.utils.metrics import compute_classification_metrics


def main() -> None:
    train_path = os.getenv("TRAIN_PATH", "data/heart_train.csv")
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "model.joblib"

    schema = DatasetSchema()
    prep = Preprocessor(schema)

    df = prep.load_csv(train_path)
    X, y = prep.split_xy(df)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = HeartRiskModel(ModelConfig(), categorical_cols=schema.categorical_cols)
    model.fit(X_train, y_train)
    model.save(str(model_path))

    proba_valid = model.predict_proba(X_valid)
    metrics = compute_classification_metrics(y_valid, proba_valid)

    print("Saved model to:", model_path)
    print("Validation metrics:")
    print(metrics)


if __name__ == "__main__":
    main()
