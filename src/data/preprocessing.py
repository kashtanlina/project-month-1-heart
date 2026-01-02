from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd


DEFAULT_DROP_COLS = ["Unnamed: 0"]
DEFAULT_ID_COL = "id"
DEFAULT_TARGET_COL = "Heart Attack Risk (Binary)"


@dataclass
class DatasetSchema:
    id_col: str = DEFAULT_ID_COL
    target_col: str = DEFAULT_TARGET_COL
    drop_cols: Tuple[str, ...] = tuple(DEFAULT_DROP_COLS)
    categorical_cols: Tuple[str, ...] = ("Gender", "Diet")


class Preprocessor:
    """
    Loads and prepares tabular data for model training and inference.

    Rules:
    - Drops technical columns (e.g. Unnamed: 0).
    - Keeps `id` for outputs but excludes it from features.
    - Ensures categorical columns exist and are typed properly.
    """

    def __init__(self, schema: Optional[DatasetSchema] = None):
        self.schema = schema or DatasetSchema()

    def load_csv(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        return df

    def split_xy(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        if self.schema.target_col not in df.columns:
            raise ValueError(f"Target column '{self.schema.target_col}' not found in dataframe.")
        y = df[self.schema.target_col].astype(int)
        X = df.drop(columns=[self.schema.target_col])
        X = self.prepare_features(X)
        return X, y

    def prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Drop technical columns if present
        for col in self.schema.drop_cols:
            if col in X.columns:
                X = X.drop(columns=[col])

        # Ensure categorical columns exist and cast to string (CatBoost handles categorical as strings well)
        for col in self.schema.categorical_cols:
            if col in X.columns:
                X[col] = X[col].astype("string")

        # Exclude id from features (keep it separately for outputs)
        if self.schema.id_col in X.columns:
            X = X.drop(columns=[self.schema.id_col])

        return X

    def extract_ids(self, df: pd.DataFrame) -> pd.Series:
        if self.schema.id_col not in df.columns:
            raise ValueError(f"ID column '{self.schema.id_col}' not found in dataframe.")
        return df[self.schema.id_col]
