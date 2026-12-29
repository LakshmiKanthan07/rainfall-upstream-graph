"""Non-neural references: no-event, climatology (B0), persistence (B1), XGBoost (B2)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

STATISTICAL = ("no_event", "climatology", "persistence")


def statistical_forecast(name: str, prepared, issue: np.ndarray):
    target = issue + prepared.lead
    if name == "no_event":
        return np.zeros_like(prepared.clim_r[target]), np.zeros_like(prepared.clim_p[target])
    if name == "climatology":
        return prepared.clim_r[target], prepared.clim_p[target]
    if name == "persistence":
        last = prepared.rain[issue]
        rain = np.where(np.isfinite(last), last, prepared.clim_r[target])
        prob = np.where(np.isfinite(last), prepared.events[issue].astype(np.float32),
                        prepared.clim_p[target])
        return rain, np.clip(prob, 1e-4, 1 - 1e-4)
    raise KeyError(name)


def tabular_features(prepared, issue: np.ndarray, rows: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Lagged node predictors + geography + issue-day season for (sample, node) pairs."""
    window = issue[rows][:, None] + np.arange(-prepared.history + 1, 1)[None, :]
    time_varying = prepared.x[window, nodes[:, None], :-2]
    season = prepared.x[issue[rows], nodes, -2:]
    return np.concatenate([time_varying.reshape(len(rows), -1), prepared.static[nodes], season], axis=1)


def _valid_pairs(prepared, issue):
    return np.nonzero(np.isfinite(prepared.rain[issue + prepared.lead]))


def train_xgboost(prepared, cfg: dict, seed: int, run_dir: Path) -> dict:
    import xgboost as xgb

    params = dict(cfg["xgboost"])
    limit = params.pop("max_train_rows")
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    started = time.time()

    def matrices(split, cap):
        issue = prepared.samples[split]
        rows, nodes = _valid_pairs(prepared, issue)
        if cap and len(rows) > cap:  # uniform subsample keeps the natural event frequency
            keep = np.sort(rng.choice(len(rows), cap, replace=False))
            rows, nodes = rows[keep], nodes[keep]
        features = tabular_features(prepared, issue, rows, nodes)
        target = issue[rows] + prepared.lead
        return features, prepared.events[target, nodes].astype(int), np.log1p(prepared.rain[target, nodes])

    x_train, e_train, r_train = matrices("train", limit)
    x_val, e_val, r_val = matrices("val", limit)
    if e_train.min() == e_train.max():
        raise ValueError("XGBoost needs both classes in the training split")
    common = dict(tree_method="hist", random_state=seed, **params)
    classifier = xgb.XGBClassifier(eval_metric="logloss", **common)
    classifier.fit(x_train, e_train, eval_set=[(x_val, e_val)], verbose=False)
    regressor = xgb.XGBRegressor(eval_metric="rmse", **common)
    regressor.fit(x_train, r_train, eval_set=[(x_val, r_val)], verbose=False)
    classifier.save_model(run_dir / "classifier.json")
    regressor.save_model(run_dir / "regressor.json")
    info = {"model": "xgboost", "ablation_id": "B2-XGB", "seed": seed, "train_rows": int(len(e_train)),
            "features": int(x_train.shape[1]), "best_iteration": int(classifier.best_iteration),
            "train_seconds": round(time.time() - started, 1)}
    (run_dir / "train.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def predict_xgboost(prepared, issue: np.ndarray, run_dir: Path):
    import xgboost as xgb

    classifier, regressor = xgb.XGBClassifier(), xgb.XGBRegressor()
    classifier.load_model(run_dir / "classifier.json")
    regressor.load_model(run_dir / "regressor.json")
    n = prepared.n_nodes
    rain = np.empty((len(issue), n), dtype=np.float32)
    prob = np.empty((len(issue), n), dtype=np.float32)
    nodes = np.arange(n)
    for s in range(len(issue)):
        features = tabular_features(prepared, issue, np.full(n, s), nodes)
        prob[s] = classifier.predict_proba(features)[:, 1]
        rain[s] = np.maximum(np.expm1(regressor.predict(features)), 0)
    return rain, prob
