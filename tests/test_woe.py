import numpy as np
import pandas as pd

from src.woe import WoETransformer

rng = np.random.default_rng(0)


def test_iv_ranks_signal_above_noise():
    x = rng.normal(size=5000)
    y = rng.binomial(1, 1 / (1 + np.exp(-(1.5 * x - 2))))
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=5000)})
    t = WoETransformer(max_bins=5).fit(X, y)
    assert t.iv_["x"] > 0.3 > t.iv_["noise"]
    # higher x means higher risk, so lower WoE
    assert np.corrcoef(X["x"], t.transform(X)["x"])[0, 1] < -0.9


def test_flags_and_zero_inflated_counts_are_binned():
    n = 10000
    late = np.where(rng.random(n) < 0.95, 0, rng.integers(1, 20, n))
    y = rng.binomial(1, np.where(late > 0, 0.4, 0.05))
    X = pd.DataFrame({"late": late, "flag": (late > 0).astype(int)})
    t = WoETransformer(max_bins=10).fit(X, y)
    assert t.iv_["late"] > 0.3 and t.iv_["flag"] > 0.3


def test_unseen_category_gets_neutral_woe():
    X = pd.DataFrame({"c": ["a", "b", None, "a"] * 50})
    y = np.array([1, 0, 0, 0] * 50)
    out = WoETransformer().fit(X, y).transform(pd.DataFrame({"c": ["z", None]}))
    assert out["c"].iloc[0] == 0.0 and np.isfinite(out["c"].iloc[1])
