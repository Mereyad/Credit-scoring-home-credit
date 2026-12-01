import numpy as np
import pytest

from src.business import best_threshold, break_even_pd, profit_curve


def test_break_even():
    assert break_even_pd(100, 500) == pytest.approx(1 / 6)


def test_profit_curve_counts():
    y = np.array([0, 0, 1, 1])
    pd_ = np.array([0.05, 0.2, 0.3, 0.9])
    c = profit_curve(y, pd_, gain=100, loss=500, thresholds=[0.1, 0.25, 0.5, 1.0])
    assert c["profit"].tolist() == [100, 200, -300, -800]
    assert c["approval_rate"].tolist() == [0.25, 0.5, 0.75, 1.0]
    assert best_threshold(c)["threshold"] == 0.25


def test_calibrated_pd_gives_break_even_optimum():
    # if PDs are calibrated, the profit-maximizing cutoff is the break-even PD
    rng = np.random.default_rng(0)
    pd_ = rng.beta(1, 12, 200_000)
    y = rng.binomial(1, pd_)
    c = profit_curve(y, pd_, gain=100, loss=500, thresholds=np.linspace(0.05, 0.4, 71))
    assert best_threshold(c)["threshold"] == pytest.approx(1 / 6, abs=0.02)
