from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score


@dataclass
class Metrics:
    roc_auc: float
    f1: float
    accuracy: float
    precision: float
    recall: float


def compute_classification_metrics(y_true, y_proba, threshold: float = 0.5) -> Metrics:
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    return Metrics(
        roc_auc=float(roc_auc_score(y_true, y_proba)),
        f1=float(f1_score(y_true, y_pred)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred)),
        recall=float(recall_score(y_true, y_pred)),
    )
