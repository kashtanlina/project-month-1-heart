from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.service.predictor import PredictorService


def parse_args():
    p = argparse.ArgumentParser(description="Generate predictions for a test CSV.")
    p.add_argument("--csv", required=True, help="Path to input test CSV (must include 'id' column).")
    p.add_argument("--model", default=os.getenv("MODEL_PATH", "artifacts/model.joblib"), help="Path to trained model.")
    p.add_argument("--out", default="predictions.csv", help="Output CSV path.")
    return p.parse_args()


def main():
    args = parse_args()
    service = PredictorService(model_path=args.model)
    result = service.predict_from_csv(args.csv)
    out_path = service.save_predictions(result, args.out)
    print(f"Saved predictions to: {out_path}")


if __name__ == "__main__":
    main()
