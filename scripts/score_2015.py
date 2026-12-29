"""Score the already-trained baseline and upstream models once on 2015, a season none of them has seen.

Nothing is trained or tuned: weights, scaling and thresholds come from 2005-2010, Platt scaling and the
warning cutoff from 2013. Fixed before any 2015 score was seen:
primary = dynamic graph, upstream minus baseline (PR-AUC, Brier skill, 7-day blocks); secondary = XGBoost.
    python scripts/score_2015.py
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ra_stgnn import calibration, metrics  # noqa: E402
from ra_stgnn.config import load_config  # noqa: E402
from ra_stgnn.experiment import Experiment, write_csv  # noqa: E402
from ra_stgnn.preprocess import build, load_processed  # noqa: E402

VERSIONS = {"baseline": "medium_2005_2014", "upstream": "upstream_2005_2014"}
OUT = ROOT / "experiments" / "test2015"
KEYS = ("dates", "valid", "event", "clim_p")


def score(label, source):
    """Seed-mean 2015 probabilities and truth for one trained study."""
    original = load_config(str(ROOT / "configs" / f"{source}.yaml"))
    cfg = load_config(str(ROOT / "configs" / f"{source}.yaml"),
                      {"output_dir": str(OUT / label), "splits": {**original["splits"], "test": {"years": [2015, 2015]}}})
    assert set(cfg["splits"]) == set(original["splits"]) and cfg["splits"]["train"] == original["splits"]["train"]
    if not (OUT / label / "processed.npz").exists():
        build(cfg)
    # Adding 2015 must not change one value of what the models were trained and calibrated on.
    old, new = load_processed(original), load_processed(cfg)
    n = len(old["dates"])
    for key in old:
        a, b = old[key], new[key][:n] if old[key].shape[:1] == (n,) else new[key]
        assert a.shape == b.shape, f"{label}: {key} changed shape"
        for i in range(0, len(a), 100):  # in pieces: whole-array comparison ran out of memory
            np.testing.assert_array_equal(a[i:i + 100], b[i:i + 100], err_msg=f"{label}: {key} changed")
    del old, new

    exp = Experiment({**cfg, "train": {**cfg["train"], "device": "cpu"}})  # the GPU driver faulted here once
    exp.out = Path(original["output_dir"])  # trained runs; only predict() is used, nothing is written there
    truth = {s: exp.truth(s) for s in ("cal", "test")}
    result = {}
    for name in ("dynamic", "xgboost"):
        assert all(exp.trained(name, s) for s in exp.seeds(name)), f"{label} {name}: a seed is missing"
        cal_raw, raw = (np.mean([exp.predict(name, s, exp.prepared.samples[split])[1]
                                 for s in exp.seeds(name)], axis=0) for split in ("cal", "test"))
        c, t = truth["cal"], truth["test"]
        params = calibration.fit_platt(cal_raw[c["valid"]], c["event"][c["valid"]])
        cutoff = calibration.best_cutoff(calibration.apply_platt(cal_raw, params)[c["valid"]], c["event"][c["valid"]])
        result[name] = calibration.apply_platt(raw, params), cutoff
        print("predicted", label, name, flush=True)
    return result, truth["test"]


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "test_access.log", "a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} 2015 test split evaluated\n")
    prob, truth = {}, None
    for label, source in VERSIONS.items():
        prob[label], t = score(label, source)
        if truth is not None:  # a paired comparison needs identical days, cells and events
            for key in KEYS:
                np.testing.assert_array_equal(truth[key], t[key])
        truth = t
    t = truth
    days = len(np.unique(t["dates"]))
    print(f"2015: {days} days {min(t['dates'])}..{max(t['dates'])}, {t['valid'].sum()} valid cell-days, "
          f"event rate {t['event'][t['valid']].mean():.4f}")

    rows = []
    for name in ("dynamic", "xgboost"):
        for label in VERSIONS:
            p, cutoff = prob[label][name]
            m = metrics.event_metrics(p, t["event"], t["clim_p"], t["valid"], cutoff)
            rows.append({"model": name, "inputs": label, **m})
            print(f"{name:8s} {label:9s} PR-AUC {m['pr_auc']:.4f}  BSS {m['bss']:.4f}  CSI {m['csi']:.3f}")
        for block in (7, 14):
            r = metrics.block_bootstrap([prob["upstream"][name][0]], [prob["baseline"][name][0]], t["event"],
                                        t["clim_p"], t["valid"], t["dates"], block, 1000)
            for key in ("pr_auc", "bss"):
                lo, hi = (float(v) for v in r[key]["ci95"])
                print(f"{name} upstream minus baseline, {block}-day blocks, {key}: "
                      f"{r[key]['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    write_csv(OUT / "scores.csv", rows)


if __name__ == "__main__":
    main()
