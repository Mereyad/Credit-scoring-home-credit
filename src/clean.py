"""Data cleaning rules that came out of the EDA (notebooks/03_eda.ipynb).

Only fixes values that are clearly wrong or are codes rather than measurements. Anything that
learns from the data (imputation, capping at a percentile) is left to the model pipeline, so it
can be fit on the training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LATE_COLS = ["late_30_59", "late_60_89", "late_90"]
LATE_CODES = [96, 98]
MAX_UTILIZATION = 10  # above this the value is not a plausible share of a credit limit


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 96 and 98 appear in all three late-payment columns at once: a reporting code, not a count.
    # The code itself is very predictive (over half of these clients default), so keep it as a flag.
    coded = df[LATE_COLS].isin(LATE_CODES).any(axis=1)
    df["late_code_flag"] = coded.astype(int)
    df.loc[coded, LATE_COLS] = np.nan

    # one client with age 0
    df.loc[df["age"] < 18, "age"] = np.nan

    # utilization far above 1 has a default rate close to the overall average, so it carries
    # no real signal and looks like a data entry error
    df.loc[df["revolving_utilization"] > MAX_UTILIZATION, "revolving_utilization"] = np.nan

    return df
