"""Score equal-weight blends of the trained models on the tuning and calibration years only.

Test data are never read. Platt parameters come from the split that is not being scored.
    python scripts/blend_check.py configs/medium_2005_2014.yaml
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

BLENDS = {  # fixed in advance, equal weights: nothing is tuned on the scores
    "dynamic + xgboost": ["dynamic", "xgboost"],
    "dynamic + convlstm": ["dynamic", "convlstm"],
    "dynamic + convlstm + xgboost": ["dynamic", "convlstm", "xgboost"],
    "all six": ["dynamic", "dynamic_regfeat", "fixed", "gru", "convlstm", "xgboost"],
}


def main():
    torch.set_num_threads(4)  # leave the processor usable for other jobs
    exp = Experiment(load_config(sys.argv[1], {"train": {"device": "cpu"}}))
    folder = exp.out / "eval" / "blend"
    folder.mkdir(parents=True, exist_ok=True)
    truth = {s: exp.truth(s) for s in ("val", "cal")}
    prob = {}
    for name in BLENDS["all six"]:
        for split in truth:
            cache = folder / f"{name}__{split}.npy"
            if not cache.exists():
                np.save(cache, np.mean([exp.predict(name, s, exp.prepared.samples[split])[1]
                                        for s in exp.seeds(name)], axis=0))
            prob[name, split] = np.load(cache)
        print("predicted", name, flush=True)
    for label, members in BLENDS.items():
        for split in truth:
            prob[label, split] = np.mean([prob[m, split] for m in members], axis=0)

    for split, other in (("val", "cal"), ("cal", "val")):
        t, o = truth[split], truth[other]
        scored = {}
        for name in [*BLENDS["all six"], *BLENDS]:
            params = calibration.fit_platt(prob[name, other][o["valid"]], o["event"][o["valid"]])
            scored[name] = calibration.apply_platt(prob[name, split], params)
            m = metrics.event_metrics(scored[name], t["event"], t["clim_p"], t["valid"], 0.5)
            print(f"{split}  {name:30s} PR-AUC {m['pr_auc']:.4f}  BSS {m['bss']:.4f}", flush=True)
        for name in BLENDS:
            res = metrics.block_bootstrap([scored[name]], [scored["dynamic"]], t["event"], t["clim_p"],
                                          t["valid"], t["dates"], 7, 300)
            print(split, name, "minus dynamic", {k: (round(res[k]["difference"], 4),
                  [round(float(v), 4) for v in res[k]["ci95"]]) for k in ("pr_auc", "bss")}, flush=True)


if __name__ == "__main__":
    main()
