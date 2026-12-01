"""Gradient boosting models and hyperparameter tuning with Optuna.

Tuning uses its own 3-fold split (different seed from the 5-fold evaluation), so the reported CV
scores are not the same folds the parameters were picked on. The held-out test set is not used here.
"""
from __future__ import annotations

import json
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
TUNE_SEED = 7

LGBM_DEFAULTS = dict(n_estimators=300, learning_rate=0.03, verbose=-1, random_state=SEED, n_jobs=4)
CATBOOST_DEFAULTS = dict(iterations=800, learning_rate=0.05, depth=6, verbose=0,
                         random_seed=SEED, thread_count=4)


def lgbm(**params) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**{**LGBM_DEFAULTS, **params})


def catboost(**params) -> cb.CatBoostClassifier:
    return cb.CatBoostClassifier(**{**CATBOOST_DEFAULTS, **params})


def _cv_auc(model, X, y, n_splits=3) -> float:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=TUNE_SEED)
    scores = []
    for tr, va in cv.split(X, y):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        scores.append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(scores))


def lgbm_space(trial: optuna.Trial) -> dict:
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 1500, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        num_leaves=trial.suggest_int("num_leaves", 8, 64, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 20, 500, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        subsample_freq=1,
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
    )


def catboost_space(trial: optuna.Trial) -> dict:
    return dict(
        iterations=trial.suggest_int("iterations", 300, 1500, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        depth=trial.suggest_int("depth", 4, 8),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
        random_strength=trial.suggest_float("random_strength", 0.1, 10, log=True),
    )


def tune(make_model, space, X, y, n_trials: int) -> optuna.Study:
    def objective(trial):
        return _cv_auc(make_model(**space(trial)), X, y)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return study


def main(train_path="data/processed/train.parquet", out_dir="reports", lgbm_trials=50, catboost_trials=20):
    from src.data import TARGET

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train = pd.read_parquet(train_path)
    X, y = train.drop(columns=TARGET), train[TARGET]
    out = Path(out_dir)
    best = {}
    for name, make, space, n in [("lightgbm", lgbm, lgbm_space, lgbm_trials),
                                 ("catboost", catboost, catboost_space, catboost_trials)]:
        study = tune(make, space, X, y, n)
        best[name] = study.best_params
        study.trials_dataframe().to_csv(out / f"tuning_{name}.csv", index=False)
        print(f"{name}: best 3-fold AUC {study.best_value:.4f} after {n} trials")
    (out / "best_params.json").write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
