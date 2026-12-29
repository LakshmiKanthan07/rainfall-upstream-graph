"""Shared synthetic experiment for the tests."""
import copy
from functools import lru_cache

import numpy as np

from ra_stgnn.config import load_config
from ra_stgnn.preprocess import build
from ra_stgnn.synthetic import make_dataset

TINY = {
    "domain": {"lat_min": 20.0, "lat_max": 22.0, "lon_min": 77.0, "lon_max": 79.0},
    "time": {"history": 7},
    "graph": {"knn": 4, "radius_km": 150.0, "max_extra": 4},
    "model": {"hidden": 16, "convlstm_hidden": 8, "adaptive_embed": 4},
    "train": {"max_epochs": 2, "patience": 2, "batch_size": 16, "seeds": [0], "device": "cpu",
              "lr": 0.01},
    "xgboost": {"n_estimators": 20, "max_depth": 3, "early_stopping_rounds": 5},
    "evaluation": {"bootstrap": 50, "block_days": [7]},
    "splits": {"train": {"years": [2000, 2001]}, "val": {"years": [2002, 2002]},
               "cal": [["2003-06-01", "2003-07-15"]], "test": [["2003-07-16", "2003-09-30"]]},
}


def tiny_config(root, **extra):
    data = make_dataset(root / "data")
    overrides = {**copy.deepcopy(TINY), **extra,
                 "data": {"era5_dir": str(data), "imd_dir": str(data)},
                 "output_dir": str(root / "out"), "name": "synthetic"}
    return load_config(None, overrides)


@lru_cache(maxsize=1)
def _built(root):
    cfg = tiny_config(root)
    return cfg, build(cfg)


def built(tmp_path_factory):
    root = tmp_path_factory.getbasetemp() / "shared"
    cfg, proc = _built(root)
    return copy.deepcopy(cfg), {k: np.array(v) for k, v in proc.items()}
