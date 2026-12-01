import numpy as np

from src.stability import psi

rng = np.random.default_rng(0)


def test_psi_same_distribution_is_small():
    assert psi(rng.normal(size=10000), rng.normal(size=10000)) < 0.02


def test_psi_shifted_distribution_is_large():
    assert psi(rng.normal(size=10000), rng.normal(1, 1, size=10000)) > 0.25
