import numpy as np
import pandas as pd
import pytest

from src.features import build_features


def make_clean():
    return pd.DataFrame({
        "monthly_income": [5000.0, np.nan, 0.0],
        "debt_ratio": [0.3, 1200.0, 800.0],
        "dependents": [2.0, np.nan, 0.0],
        "revolving_utilization": [0.5, 1.4, np.nan],
        "open_credit_lines": [5, 0, 3],
        "real_estate_loans": [1, 0, 0],
        "late_30_59": [1.0, 0.0, np.nan],
        "late_60_89": [0.0, 0.0, np.nan],
        "late_90": [2.0, 0.0, np.nan],
    })


def test_debt_features():
    out = build_features(make_clean())
    assert out["monthly_debt"].tolist() == pytest.approx([1500.0, 1200.0, 800.0])
    assert out.loc[0, "debt_ratio"] == pytest.approx(0.3)
    assert out[["debt_ratio", "monthly_income"]].iloc[1:].isna().all().all()
    assert out["income_missing"].tolist() == [0, 1, 0]
    assert out["income_zero"].tolist() == [0, 0, 1]
    assert out.loc[0, "free_income"] == pytest.approx(3500.0)
    assert out.loc[0, "income_per_person"] == pytest.approx(5000 / 3)
    assert out["over_limit"].tolist() == [0, 1, 0]
    assert out["no_credit_lines"].tolist() == [0, 1, 0]


def test_delinquency_features():
    out = build_features(make_clean())
    assert out.loc[0, "late_total"] == 3 and out.loc[0, "late_severity"] == 1 + 6
    assert out["ever_late"].tolist() == [1, 0, 0]
    assert out["ever_late_60_plus"].tolist() == [1, 0, 0]
    assert np.isnan(out.loc[2, "late_total"])  # coded rows stay missing, not zero


def test_input_not_modified():
    df = make_clean()
    build_features(df)
    assert df.loc[1, "debt_ratio"] == 1200.0
