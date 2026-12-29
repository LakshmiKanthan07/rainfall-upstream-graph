"""YAML configuration with defaults. Paths are resolved relative to the project root."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULTS: dict = {
    "name": "experiment",
    "data": {
        "era5_dir": "../data",
        "imd_dir": "../data",
        # Predictors from blueprint section 9.1. Missing ones are reported and,
        # unless require_all_variables is true, dropped for every model alike.
        "variables": ["u850", "v850", "q850", "w500", "tcwv", "msl", "t2m"],
        "require_all_variables": True,
        # [dlat, dlon] in degrees: also give each node the predictors at this offset, e.g. [-1, 3]
        # for the Bay of Bengal side, where monsoon lows arrive from. Must stay on the ERA5 grid.
        "upstream": None,
    },
    "domain": {"lat_min": 18.0, "lat_max": 26.0, "lon_min": 73.0, "lon_max": 85.0,
               "min_valid_fraction": 0.9},
    "time": {"history": 14, "lead": 1, "day_boundary_utc": 3, "season_months": [6, 7, 8, 9],
             "extra_train": []},  # extra training target ranges outside the season
    "events": {"wet_mm": 1.0, "quantile": 0.95, "secondary_quantiles": [0.99],
               "fixed_mm": [64.5, 115.6, 204.5], "min_wet_days": 20},
    "climatology": {"half_window": 15, "min_samples": 30, "shrinkage": 10.0},
    # Trailing wet/dry spell rule: |z| > z_threshold on each of the last persist_days days.
    "regimes": {"z_threshold": 1.0, "persist_days": 3},
    "graph": {"knn": 8, "radius_km": 300.0, "max_extra": 8},
    "model": {"hidden": 64, "layers": 2, "experts": 3, "dropout": 0.1, "share_messages": False,
              "convlstm_hidden": 32, "adaptive_embed": 10,
              "skip_issue_day": False, "init_base_rate": False},
    "train": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 4, "max_epochs": 60, "patience": 10,
              "clip": 1.0, "amp": True, "seeds": [0, 1, 2],
              "lambda_rain": 1.0, "lambda_event": 1.0, "lambda_gate": 0.05,
              "huber_delta": 1.0, "device": "auto"},
    "xgboost": {"n_estimators": 600, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8,
                "colsample_bytree": 0.8, "early_stopping_rounds": 30, "max_train_rows": 2_000_000},
    "splits": {},
    "models": ["climatology", "persistence", "xgboost", "gru", "convlstm", "fixed", "dynamic",
               "dynamic_regfeat", "full"],
    "primary_model": "full",
    "primary_contrast": "dynamic",
    "evaluation": {"bootstrap": 1000, "block_days": [7, 14], "fss_windows": [1, 3, 5],
                   "fss_uniform_mm": 64.5, "ensemble": False},
    "lock_test": True,
    "output_dir": None,
}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and key != "splits":
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg = _merge(cfg, user)
    if overrides:
        cfg = _merge(cfg, overrides)
    for key in ("era5_dir", "imd_dir"):
        p = Path(cfg["data"][key])
        cfg["data"][key] = str(p if p.is_absolute() else (PROJECT_ROOT / p).resolve())
    out = Path(cfg["output_dir"] or f"experiments/{cfg['name']}")
    cfg["output_dir"] = str(out if out.is_absolute() else PROJECT_ROOT / out)
    return cfg
