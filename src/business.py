"""Turning predicted PDs into approve/reject decisions.

The data has no loan amounts or interest rates, so the economics are a simple per-loan model:
an approved client who repays earns the bank `gain`, an approved client who defaults costs `loss`,
and a rejected client earns and costs nothing. Only the ratio loss/gain matters for the decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def break_even_pd(gain: float, loss: float) -> float:
    """Approving is worth it when expected profit (1 - pd) * gain - pd * loss is positive."""
    return gain / (gain + loss)


def profit_curve(y, pd_, gain: float, loss: float, thresholds=None) -> pd.DataFrame:
    """Profit and portfolio stats when approving every client with PD below each threshold."""
    y = np.asarray(y)
    pd_ = np.asarray(pd_, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0.005, 0.6, 120)
    n, rows = len(y), []
    for t in thresholds:
        approved = pd_ < t
        goods = int(((y == 0) & approved).sum())
        bads = int(((y == 1) & approved).sum())
        rows.append({
            "threshold": t,
            "approval_rate": approved.mean(),
            "bad_rate_approved": bads / max(approved.sum(), 1),
            "defaults_rejected": 1 - bads / max(y.sum(), 1),
            "profit": goods * gain - bads * loss,
            "profit_per_applicant": (goods * gain - bads * loss) / n,
        })
    return pd.DataFrame(rows)


def best_threshold(curve: pd.DataFrame) -> pd.Series:
    return curve.loc[curve["profit"].idxmax()]
