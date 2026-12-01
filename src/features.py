"""Feature engineering.

All features here are computed row by row from a single client's own values, so nothing is learned
from other clients and they can be built before the train/test split without leaking information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.clean import LATE_COLS


def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    out = a / b
    return out.replace([np.inf, -np.inf], np.nan)


def add_debt_features(df: pd.DataFrame) -> pd.DataFrame:
    income = df["monthly_income"]
    # Income of 0 or 1 is not a usable denominator. In those rows, and when income is missing,
    # debt_ratio in the source file is the monthly debt amount itself, not a ratio.
    usable = income > 1
    df["income_missing"] = income.isna().astype(int)
    df["income_zero"] = (income <= 1).astype(int)

    df["monthly_debt"] = np.where(usable, df["debt_ratio"] * income, df["debt_ratio"])
    df["debt_ratio"] = df["debt_ratio"].where(usable)
    df["monthly_income"] = income.where(usable)

    df["free_income"] = df["monthly_income"] - df["monthly_debt"]
    df["income_per_person"] = _ratio(df["monthly_income"], df["dependents"].fillna(0) + 1)
    df["over_limit"] = (df["revolving_utilization"] > 1).astype(int)
    df["other_credit_lines"] = (df["open_credit_lines"] - df["real_estate_loans"]).clip(lower=0)
    df["no_credit_lines"] = (df["open_credit_lines"] == 0).astype(int)
    return df


def add_delinquency_features(df: pd.DataFrame) -> pd.DataFrame:
    late = df[LATE_COLS]
    df["late_total"] = late.sum(axis=1, min_count=1)
    # weight later delays more: a 90+ day delay says more than a 30 day one
    df["late_severity"] = (late * [1, 2, 3]).sum(axis=1, min_count=1)
    df["ever_late"] = (df["late_total"] > 0).astype(int)
    df["ever_late_60_plus"] = (late[["late_60_89", "late_90"]].sum(axis=1) > 0).astype(int)
    df["late_per_credit_line"] = _ratio(df["late_total"], df["open_credit_lines"] + 1)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expects the output of src.clean.clean."""
    df = df.copy()
    df = add_debt_features(df)
    df = add_delinquency_features(df)
    return df


def main(table_path: str = "data/processed/model_table.parquet", out_dir: str = "data/processed") -> None:
    from pathlib import Path

    from src.clean import clean
    from src.data import TARGET
    from src.split import split

    df = build_features(clean(pd.read_parquet(table_path)))
    train, test = split(df)
    train.to_parquet(Path(out_dir) / "train.parquet")
    test.to_parquet(Path(out_dir) / "test.parquet")
    print(f"train {len(train):,} rows ({train[TARGET].mean():.2%} default), "
          f"test {len(test):,} rows ({test[TARGET].mean():.2%} default), {df.shape[1] - 1} features")


if __name__ == "__main__":
    main()
