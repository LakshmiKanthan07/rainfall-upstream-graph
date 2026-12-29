"""Compare model changes on expanding-window folds inside the training and validation months.

    python scripts/cross_validate.py --config configs/pilot_2010.yaml --out experiments/cv

The test split is never read: folds are listed below and end on 31 August.
Early stopping uses each fold's own validation block, so the scores are optimistic in
level; they are only for ranking variants that are all treated the same way.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ra_stgnn.config import load_config  # noqa: E402
from ra_stgnn.experiment import Experiment  # noqa: E402
from ra_stgnn.metrics import average_precision  # noqa: E402
from ra_stgnn.preprocess import build  # noqa: E402

FOLDS = [
    {"train": [["2010-06-01", "2010-06-30"]], "val": [["2010-07-01", "2010-07-20"]]},
    {"train": [["2010-06-01", "2010-07-20"]], "val": [["2010-07-21", "2010-08-10"]]},
    {"train": [["2010-06-01", "2010-08-10"]], "val": [["2010-08-11", "2010-08-31"]]},
]
BASE_VARIABLES = ["u850", "v850", "q850", "w500", "tcwv", "msl", "t2m"]
VARIANTS = {
    "base": {},
    "derived": {"data": {"variables": BASE_VARIABLES + ["vort850", "mfc850"]}},
    "skip": {"model": {"skip_issue_day": True}},
    "base_rate": {"model": {"init_base_rate": True}},
    "small": {"model": {"hidden": 32, "dropout": 0.2}},
    "may": {"time": {"extra_train": [["2010-05-16", "2010-05-31"]]}},
    # Blueprint section 9-10 tuning ranges.
    "hist7": {"time": {"history": 7}},
    "lr3e4": {"train": {"lr": 3e-4}},
    "gate0": {"train": {"lambda_gate": 0.0}},
    "gate01": {"train": {"lambda_gate": 0.1}},
}


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for key, value in b.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and key in out else value
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="experiments/cv")
    parser.add_argument("--models", nargs="+", default=["dynamic", "full"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        help="names from VARIANTS; join with + to combine, e.g. skip+derived")
    args = parser.parse_args()
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in args.variants:
        override: dict = {}
        for part in variant.split("+"):
            override = merge(override, VARIANTS[part])
        override["output_dir"] = str(out / variant)
        override["train"] = merge(override.get("train", {}), {"seeds": args.seeds})
        cfg = load_config(args.config, {**override, "splits": FOLDS[0]})
        assert max(end for fold in FOLDS for spec in fold.values() for _, end in spec) <= "2010-08-31"
        build(cfg)
        for number, fold in enumerate(FOLDS, 1):
            exp = Experiment({**cfg, "splits": fold})
            issue = exp.prepared.samples["val"]
            truth = exp.truth("val")
            for name in args.models:
                for seed in args.seeds:
                    info = exp.fit(name, seed)
                    prob = exp.predict(name, seed, issue)[1]
                    rows.append({"variant": variant, "model": name, "fold": number, "seed": seed,
                                 "val_bss": info["best_val_bss"],
                                 "val_pr_auc": average_precision(prob[truth["valid"]],
                                                                 truth["event"][truth["valid"]]),
                                 "best_epoch": info["best_epoch"]})
        with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for name in args.models:
            sel = [r for r in rows if r["variant"] == variant and r["model"] == name]
            print(f"{variant:28s} {name:8s} BSS {np.mean([r['val_bss'] for r in sel]):+.4f}  "
                  f"PR-AUC {np.mean([r['val_pr_auc'] for r in sel]):.4f}  "
                  "by fold " + " ".join(f"{np.mean([r['val_bss'] for r in sel if r['fold'] == k]):+.3f}"
                                        for k in (1, 2, 3)), flush=True)


if __name__ == "__main__":
    main()
