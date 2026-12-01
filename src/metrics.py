"""Metrics for binary scoring models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def gini(y_true, y_score) -> float:
    """Gini = 2 * ROC-AUC - 1."""
    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def ks_statistic(y_true, y_score) -> float:
    """Max distance between the score CDFs of bads and goods."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(y_score, kind="mergesort")
    y_sorted, s_sorted = y_true[order], y_score[order]
    n_bad = y_sorted.sum()
    n_good = len(y_sorted) - n_bad
    cdf_bad = np.cumsum(y_sorted) / n_bad
    cdf_good = np.cumsum(1 - y_sorted) / n_good
    # only compare at the edges of tied score values
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    return float(np.max(np.abs(cdf_bad[last] - cdf_good[last])))


def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD vs observed default rate in quantile bins."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    out = df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    return out.reset_index()


def summary(y_true, y_prob) -> dict:
    auc = roc_auc_score(y_true, y_prob)
    return {
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_statistic(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
    }
