"""Binning, weight of evidence and information value.

WoE = ln(share of goods / share of bads), so higher WoE means lower risk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MISSING = "__missing__"


def _bin_edges(x: pd.Series, max_bins: int) -> np.ndarray:
    qs = np.unique(np.nanquantile(x.dropna(), np.linspace(0, 1, max_bins + 1)))
    if len(qs) >= 4:
        qs[0], qs[-1] = -np.inf, np.inf
        return qs
    # Quantiles collapse when most values are the same (e.g. counts that are 0 for 90% of
    # clients). Then give each of the smallest values its own bin and group the rest.
    vals = np.sort(x.dropna().unique())[:max_bins]
    mids = (vals[:-1] + vals[1:]) / 2
    return np.r_[-np.inf, mids, np.inf]


def assign_bins(x: pd.Series, edges: np.ndarray | None) -> pd.Series:
    if edges is None:  # categorical
        return x.astype(object).where(x.notna(), MISSING).astype(str)
    b = pd.cut(x, edges, include_lowest=True).astype(str)
    return b.where(x.notna(), MISSING)


def woe_table(bins: pd.Series, y: pd.Series, eps: float = 0.5) -> pd.DataFrame:
    """WoE/IV table for given bins. eps smooths empty cells."""
    t = pd.DataFrame({"bin": bins.values, "y": np.asarray(y)}).groupby("bin")["y"].agg(["size", "sum"])
    t.columns = ["n", "bad"]
    t["good"] = t["n"] - t["bad"]
    dist_good = (t["good"] + eps) / (t["good"].sum() + eps * len(t))
    dist_bad = (t["bad"] + eps) / (t["bad"].sum() + eps * len(t))
    t["bad_rate"] = t["bad"] / t["n"]
    t["woe"] = np.log(dist_good / dist_bad)
    t["iv"] = (dist_good - dist_bad) * t["woe"]
    return t.reset_index()


def information_value(bins: pd.Series, y: pd.Series) -> float:
    return float(woe_table(bins, y)["iv"].sum())


class WoETransformer(BaseEstimator, TransformerMixin):
    """Quantile binning, then values replaced by WoE. Fit on the training fold only."""

    def __init__(self, max_bins: int = 10, min_iv: float = 0.0):
        self.max_bins = max_bins
        self.min_iv = min_iv

    def fit(self, X: pd.DataFrame, y):
        self.edges_, self.maps_, self.iv_ = {}, {}, {}
        for col in X.columns:
            is_num = pd.api.types.is_numeric_dtype(X[col])
            # columns with few distinct values (flags, small counts) get one bin per value
            few_values = X[col].nunique() <= self.max_bins
            edges = _bin_edges(X[col], self.max_bins) if is_num and not few_values else None
            t = woe_table(assign_bins(X[col], edges), y)
            self.edges_[col] = edges
            self.maps_[col] = dict(zip(t["bin"], t["woe"]))
            self.iv_[col] = float(t["iv"].sum())
        self.features_ = [c for c in X.columns if self.iv_[c] >= self.min_iv]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.features_:
            b = assign_bins(X[col], self.edges_[col])
            out[col] = b.map(self.maps_[col]).fillna(0.0).astype(float)  # unseen category gets neutral WoE
        return pd.DataFrame(out, index=X.index)
