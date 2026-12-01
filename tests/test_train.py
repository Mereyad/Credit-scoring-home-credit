import json

import numpy as np
import pandas as pd

from src.train import fit_final


def test_fit_final_uses_saved_params(tmp_path):
    rng = np.random.default_rng(0)
    n = 1000
    train = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    train["default"] = rng.binomial(1, 1 / (1 + np.exp(-(2 * train["a"] - 2))))
    params = {"lightgbm": {"n_estimators": 30, "num_leaves": 7, "learning_rate": 0.1}}
    path = tmp_path / "params.json"
    path.write_text(json.dumps(params))
    model = fit_final(train, str(path))
    assert model.n_estimators == 30 and model.num_leaves == 7
    assert model.predict_proba(train[["a", "b"]]).shape == (n, 2)
