"""Fit the final model (tuned LightGBM) on the whole training set and save it."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.boosting import lgbm
from src.data import TARGET


def fit_final(train: pd.DataFrame, params_path: str = "reports/best_params.json") -> lgb.LGBMClassifier:
    params = json.loads(Path(params_path).read_text())["lightgbm"]
    X, y = train.drop(columns=TARGET), train[TARGET]
    return lgbm(**params, subsample_freq=1).fit(X, y)


def main(train_path="data/processed/train.parquet", out="models/lightgbm.txt"):
    model = fit_final(pd.read_parquet(train_path))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
