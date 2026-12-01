"""Fixed train/test split.

The test set is put aside once and only used at the very end to report final results. All model
selection (cross-validation, tuning, threshold choice) happens on the training part.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import TARGET

SEED = 42
TEST_SIZE = 0.2


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
