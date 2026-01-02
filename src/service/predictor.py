from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import pandas as pd

from src.data.preprocessing import Preprocessor, DatasetSchema
from src.model.model import HeartRiskModel


@dataclass
class PredictionResult:
    predictions_df: pd.DataFrame


class PredictorService:
    """
    High-level service used by CLI and FastAPI.

    It:
    - loads a CSV
    - prepares features
    - loads the trained model
    - produces predictions.csv with columns: id, prediction
    """

    def __init__(self, model_path: str, schema: Optional[DatasetSchema] = None):
        self.schema = schema or DatasetSchema()
        self.prep = Preprocessor(self.schema)
        self.model = HeartRiskModel(categorical_cols=self.schema.categorical_cols).load(model_path)

    def predict_from_csv(self, input_csv_path: str) -> PredictionResult:
        df = self.prep.load_csv(input_csv_path)
        ids = self.prep.extract_ids(df)
        X = self.prep.prepare_features(df)

        proba = self.model.predict_proba(X)
        out = pd.DataFrame({"id": ids, "prediction": proba})
        return PredictionResult(predictions_df=out)

    def save_predictions(self, result: PredictionResult, output_csv_path: str) -> str:
        result.predictions_df.to_csv(output_csv_path, index=False)
        return output_csv_path
