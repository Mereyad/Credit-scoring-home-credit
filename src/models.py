"""Model pipelines and cross-validation.

Every step that learns from data (imputation, scaling, binning, feature selection) is inside the
pipeline, so during cross-validation it is fit on the training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import metrics
from src.woe import WoETransformer

SEED = 42

# heavy right tails: log1p makes them usable for a linear model
SKEWED = ["revolving_utilization", "monthly_income", "monthly_debt", "income_per_person",
          "open_credit_lines", "other_credit_lines", "real_estate_loans", "dependents",
          "late_30_59", "late_60_89", "late_90", "late_total", "late_severity", "late_per_credit_line"]


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Keep columns in the given order, dropping any that correlates above `threshold`
    with a column already kept. Put the most informative columns first."""

    def __init__(self, threshold: float = 0.7, order: list[str] | None = None):
        self.threshold = threshold
        self.order = order

    def fit(self, X: pd.DataFrame, y=None):
        cols = list(self.order or X.columns)
        cols = [c for c in cols if c in X.columns]
        corr = X[cols].corr().abs()
        self.keep_ = []
        for c in cols:
            if all(corr.loc[c, k] <= self.threshold for k in self.keep_):
                self.keep_.append(c)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.keep_]


def logreg_plain(features: list[str]) -> Pipeline:
    """Median imputation + missing flags, log for skewed columns, scaling, logistic regression."""
    skewed = [c for c in features if c in SKEWED]
    other = [c for c in features if c not in SKEWED]
    pre = ColumnTransformer([
        ("skewed", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                 FunctionTransformer(_signed_log1p)), skewed),
        ("other", SimpleImputer(strategy="median", add_indicator=True), other),
    ])
    return Pipeline([
        ("pre", pre),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1.0, max_iter=2000)),
    ])


class WoEScorecard(BaseEstimator):
    """Classic scorecard: WoE binning, drop weak (IV < min_iv) and redundant (corr > max_corr)
    features, then logistic regression on the WoE values."""

    def __init__(self, max_bins: int = 10, min_iv: float = 0.02, max_corr: float = 0.7, C: float = 1.0):
        self.max_bins = max_bins
        self.min_iv = min_iv
        self.max_corr = max_corr
        self.C = C

    def fit(self, X: pd.DataFrame, y):
        self.woe_ = WoETransformer(max_bins=self.max_bins, min_iv=self.min_iv).fit(X, y)
        W = self.woe_.transform(X)
        order = sorted(W.columns, key=lambda c: -self.woe_.iv_[c])
        self.filter_ = CorrelationFilter(self.max_corr, order).fit(W)
        self.features_ = list(self.filter_.keep_)
        # With WoE inputs every coefficient should be negative (higher WoE = safer client).
        # A positive one means the feature only corrects for another correlated feature,
        # which makes the scorecard hard to explain, so drop it and refit.
        while True:
            self.model_ = LogisticRegression(C=self.C, max_iter=2000).fit(W[self.features_], y)
            coef = pd.Series(self.model_.coef_[0], index=self.features_)
            if (coef <= 0).all():
                break
            self.features_.remove(coef.idxmax())
        self.classes_ = self.model_.classes_
        return self

    def _woe(self, X):
        return self.woe_.transform(X)[self.features_]

    def predict_proba(self, X):
        return self.model_.predict_proba(self._woe(X))

    def coefficients(self) -> pd.DataFrame:
        return pd.DataFrame({
            "iv": [self.woe_.iv_[c] for c in self.features_],
            "coef": self.model_.coef_[0],
        }, index=self.features_).sort_values("iv", ascending=False)


def cross_validate(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> tuple[pd.DataFrame, np.ndarray]:
    """Stratified k-fold CV. Returns per-fold metrics and out-of-fold predictions."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    rows = []
    for fold, (tr, va) in enumerate(cv.split(X, y), 1):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        rows.append({"fold": fold, **metrics.summary(y.iloc[va], p)})
    return pd.DataFrame(rows).set_index("fold"), oof
