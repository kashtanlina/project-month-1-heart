from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression


@dataclass
class ModelConfig:
    random_state: int = 42
    max_iter: int = 500
    C: float = 1.0
    class_weight: str | None = "balanced"
    solver: str = "liblinear"


class HeartRiskModel:
    """Binary classifier for heart attack risk.

    Implementation: scikit-learn Pipeline
    - imputes missing values
    - one-hot encodes categorical features
    - trains Logistic Regression

    Output of `predict_proba` is probability of class=1 (high risk).
    """

    def __init__(self, config: Optional[ModelConfig] = None, categorical_cols: Optional[Sequence[str]] = None):
        self.config = config or ModelConfig()
        self.categorical_cols = list(categorical_cols or ["Gender", "Diet"])
        self.pipeline: Optional[Pipeline] = None

    def _build_pipeline(self, X: pd.DataFrame) -> Pipeline:
        cat_cols = [c for c in self.categorical_cols if c in X.columns]
        num_cols = [c for c in X.columns if c not in cat_cols]

        numeric = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ])

        categorical = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric, num_cols),
                ("cat", categorical, cat_cols),
            ],
            remainder="drop",
        )

        clf = LogisticRegression(
            max_iter=self.config.max_iter,
            C=self.config.C,
            class_weight=self.config.class_weight,
            solver=self.config.solver,
            random_state=self.config.random_state,
        )

        return Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", clf),
        ])

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "HeartRiskModel":
        self.pipeline = self._build_pipeline(X_train)
        self.pipeline.fit(X_train, y_train)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model is not trained/loaded.")
        return self.pipeline.predict_proba(X)[:, 1]

    def save(self, path: str) -> None:
        if self.pipeline is None:
            raise RuntimeError("Model is not trained.")
        joblib.dump(self.pipeline, path)

    def load(self, path: str) -> "HeartRiskModel":
        self.pipeline = joblib.load(path)
        return self
