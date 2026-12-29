"""Compare the Bay of Bengal predictors with the ten-year baseline on the tuning and calibration years only.

Test data are never read. Platt parameters come from the split that is not being scored.
Needs the baseline predictions cached by scripts/blend_check.py.
    python scripts/upstream_check.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ra_stgnn import calibration, metrics  # noqa: E402
from ra_stgnn.config import load_config  # noqa: E402
from ra_stgnn.experiment import Experiment  # noqa: E402

SPLITS = {"val": "cal", "cal": "val"}  # scored split: split that fits its calibration


def load(name):
    return Experiment(load_config(str(ROOT / "configs" / f"{name}.yaml"), {"train": {"device": "cpu"}}))


def main():
    torch.set_num_threads(8)
    base = load("medium_2005_2014")
    cache = base.out / "eval" / "blend"
    truth = {s: base.truth(s) for s in SPLITS}
    del base  # memory: only one prepared dataset at a time
    exp = load("upstream_2005_2014")
    for s in SPLITS:  # a paired comparison needs identical days, cells and events
        for key in ("dates", "valid", "event", "clim_p"):
            np.testing.assert_array_equal(truth[s][key], exp.truth(s)[key])
    for name in ("dynamic", "xgboost"):
        seeds = {s: [exp.predict(name, s_, exp.prepared.samples[s])[1] for s_ in exp.seeds(name)] for s in SPLITS}
        for split, other in SPLITS.items():
            t, o = truth[split], truth[other]

            def scored(p_split, p_other):
                params = calibration.fit_platt(p_other[o["valid"]], o["event"][o["valid"]])
                return calibration.apply_platt(p_split, params)

            old = scored(np.load(cache / f"{name}__{split}.npy"), np.load(cache / f"{name}__{other}.npy"))
            new = scored(np.mean(seeds[split], axis=0), np.mean(seeds[other], axis=0))
            for label, p in (("baseline", old), ("upstream", new)):
                m = metrics.event_metrics(p, t["event"], t["clim_p"], t["valid"], 0.5)
                print(f"{split} {name:8s} {label:9s} PR-AUC {m['pr_auc']:.4f}  BSS {m['bss']:.4f}", flush=True)
            for block in (7, 14):
                r = metrics.block_bootstrap([new], [old], t["event"], t["clim_p"], t["valid"], t["dates"], block, 500)
                print(split, name, f"upstream minus baseline, {block}-day blocks", {
                    k: (round(r[k]["difference"], 4), [round(float(v), 4) for v in r[k]["ci95"]])
                    for k in ("pr_auc", "bss")}, flush=True)


if __name__ == "__main__":
    main()
