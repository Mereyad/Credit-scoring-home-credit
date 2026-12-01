import pandas as pd
import pytest

from src.data import ID, TARGET, build_table, split_sources


def make_raw(n=5):
    return pd.DataFrame({
        ID: range(1, n + 1), TARGET: [0, 1, 0, 0, 1][:n],
        "age": [30, 45, 50, 61, 22][:n], "monthly_income": [3000, None, 5000, 7000, 1200][:n],
        "dependents": [0, 2, None, 1, 0][:n], "revolving_utilization": [0.1, 0.9, 0.3, 0.0, 1.2][:n],
        "debt_ratio": [0.2, 0.5, 0.4, 0.1, 0.9][:n], "open_credit_lines": [3, 10, 5, 7, 2][:n],
        "real_estate_loans": [0, 1, 1, 2, 0][:n], "late_30_59": [0, 2, 0, 0, 1][:n],
        "late_60_89": [0, 1, 0, 0, 0][:n], "late_90": [0, 1, 0, 0, 3][:n],
    })


def test_roundtrip_gives_back_the_original():
    raw = make_raw()
    table = build_table(split_sources(raw))
    expected = raw.set_index(ID)[table.columns]
    pd.testing.assert_frame_equal(table, expected)


def test_duplicate_id_in_a_source_fails():
    s = split_sources(make_raw())
    s["credit"] = pd.concat([s["credit"], s["credit"].iloc[[0]]])
    with pytest.raises(pd.errors.MergeError):
        build_table(s)


def test_client_missing_from_a_source_fails():
    s = split_sources(make_raw())
    s["delinquency"] = s["delinquency"].iloc[1:]
    with pytest.raises(ValueError, match="no record in delinquency"):
        build_table(s)
