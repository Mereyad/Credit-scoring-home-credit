import numpy as np
import pandas as pd

from src.models import CorrelationFilter, WoEScorecard, cross_validate, logreg_plain

rng = np.random.default_rng(0)


def make_data(n=3000):
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    X = pd.DataFrame({"x1": x1, "x1_copy": x1 + rng.normal(scale=0.05, size=n),
                      "x2": x2, "noise": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.1, "x2"] = np.nan
    y = pd.Series(rng.binomial(1, 1 / (1 + np.exp(-(1.5 * x1 + np.nan_to_num(x2) - 2)))))
    return X, y


def test_correlation_filter_drops_near_duplicate():
    X, _ = make_data()
    f = CorrelationFilter(0.7, order=["x1", "x1_copy", "x2", "noise"]).fit(X)
    assert f.keep_ == ["x1", "x2", "noise"]


def test_scorecard_keeps_one_of_two_duplicates():
    X, y = make_data()
    m = WoEScorecard().fit(X, y)
    assert ("x1" in m.features_) != ("x1_copy" in m.features_)  # exactly one of the near-duplicates
    assert "x2" in m.features_
    assert (m.model_.coef_ <= 0).all()


def test_cross_validate_learns_signal():
    X, y = make_data()
    folds, oof = cross_validate(logreg_plain(list(X.columns)), X, y, n_splits=3)
    assert folds["roc_auc"].mean() > 0.75
    assert len(oof) == len(y) and ((oof > 0) & (oof < 1)).all()
