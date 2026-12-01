import numpy as np
import pandas as pd

from src.boosting import catboost, lgbm, lgbm_space, tune

rng = np.random.default_rng(0)


def make_data(n=2000):
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.1, "b"] = np.nan  # boosting handles missing values natively
    y = pd.Series(rng.binomial(1, 1 / (1 + np.exp(-(2 * X["a"] - 2)))))
    return X, y


def test_models_fit_with_missing_values():
    X, y = make_data()
    for m in (lgbm(n_estimators=50), catboost(iterations=50)):
        p = m.fit(X, y).predict_proba(X)[:, 1]
        assert ((p > 0) & (p < 1)).all()


def test_tune_returns_valid_params():
    X, y = make_data()
    study = tune(lgbm, lgbm_space, X, y, n_trials=2)
    assert len(study.trials) == 2 and 0.5 < study.best_value <= 1
    assert "num_leaves" in study.best_params
