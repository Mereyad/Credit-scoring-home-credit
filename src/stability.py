"""Population stability index (PSI) for scores and features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected, actual, n_bins: int = 10, eps: float = 1e-6) -> float:
    """PSI with bins taken from quantiles of the expected (baseline) sample.

    Rule of thumb: < 0.1 stable, 0.1-0.25 some shift, > 0.25 significant shift.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def csi_report(base: pd.DataFrame, current: pd.DataFrame, n_bins: int = 10) -> pd.Series:
    cols = base.select_dtypes("number").columns
    return pd.Series(
        {c: psi(base[c].dropna(), current[c].dropna(), n_bins) for c in cols}, name="psi"
    ).sort_values(ascending=False)
