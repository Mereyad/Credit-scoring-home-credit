"""Build the modeling table.

The Kaggle file is a single flat table. In a bank the same information would live in different
systems: the client profile in the CRM, credit lines and balances in the loan system, and late
payments in the collections/bureau data. To keep the pipeline realistic, `split_sources` cuts the
raw file into those three tables keyed by client_id, and `build_table` joins them back with checks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TARGET = "default"
ID = "client_id"

RENAME = {
    "Unnamed: 0": ID,
    "SeriousDlqin2yrs": TARGET,
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

SOURCES = {
    "profile": ["age", "monthly_income", "dependents"],
    "credit": ["revolving_utilization", "debt_ratio", "open_credit_lines", "real_estate_loans"],
    "delinquency": ["late_30_59", "late_60_89", "late_90"],
}


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(RENAME) - set(df.columns)
    if missing:
        raise ValueError(f"unexpected file format, missing columns: {sorted(missing)}")
    return df.rename(columns=RENAME)


def split_sources(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Three feature tables plus a labels table, all keyed by client_id."""
    out = {name: df[[ID] + cols].copy() for name, cols in SOURCES.items()}
    out["labels"] = df[[ID, TARGET]].copy()
    return out


def build_table(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the sources on client_id, starting from the labels table."""
    table = sources["labels"]
    if table[ID].duplicated().any():
        raise ValueError("duplicate client_id in labels")
    for name in SOURCES:
        before = len(table)
        # one_to_one makes pandas raise if any source has duplicate ids
        table = table.merge(sources[name], on=ID, how="left", validate="one_to_one")
        if len(table) != before:
            raise ValueError(f"row count changed after joining {name}")
        unmatched = ~table[ID].isin(sources[name][ID])
        if unmatched.any():
            raise ValueError(f"{unmatched.sum()} clients have no record in {name}")
    return table.set_index(ID).sort_index()


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dtype": table.dtypes.astype(str),
        "missing": table.isna().sum(),
        "missing_pct": (table.isna().mean() * 100).round(2),
        "unique": table.nunique(),
    })


def main(raw_path: str, interim_dir: str, out_path: str) -> None:
    interim = Path(interim_dir)
    interim.mkdir(parents=True, exist_ok=True)
    sources = split_sources(load_raw(raw_path))
    for name, frame in sources.items():
        frame.to_csv(interim / f"{name}.csv", index=False)
    table = build_table(sources)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path)
    print(f"{len(table):,} clients, {table.shape[1] - 1} features, default rate {table[TARGET].mean():.2%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/cs-training.csv")
    p.add_argument("--interim", default="data/interim")
    p.add_argument("--out", default="data/processed/model_table.parquet")
    a = p.parse_args()
    main(a.raw, a.interim, a.out)
