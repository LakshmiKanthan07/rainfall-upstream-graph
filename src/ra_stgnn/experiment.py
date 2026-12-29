"""Glue: processed data -> samples + graph -> fit / predict / evaluate."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch

from . import baselines, calibration, metrics, regimes, train
from .datasets import prepare
from .graphs import build_graph
from .models import SPECS, build_model
from .preprocess import load_processed


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


class Experiment:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.out = Path(cfg["output_dir"])
        self.proc = load_processed(cfg)
        self.prepared = prepare(self.proc, cfg)
        g = cfg["graph"]
        self.graph = build_graph(self.proc["lat"], self.proc["lon"], self.proc["elevation"],
                                 self.prepared.rain[self.prepared.masks["train"]],
                                 g["knn"], g["radius_km"], g["max_extra"])

    # ---------------------------------------------------------------- fitting
    def run_dir(self, name: str, seed: int) -> Path:
        return self.out / "runs" / name / f"seed{seed}"

    def seeds(self, name: str) -> list[int]:
        return [0] if name in baselines.STATISTICAL else list(self.cfg["train"]["seeds"])

    def _model(self, name: str):
        return build_model(name, self.prepared, self.graph, self.proc["row"], self.proc["col"],
                           self.cfg["model"])

    def fit(self, name: str, seed: int) -> dict:
        if name in baselines.STATISTICAL:
            return {"model": name, "seed": seed}
        if name == "xgboost":
            return baselines.train_xgboost(self.prepared, self.cfg, seed, self.run_dir(name, seed))
        if name not in SPECS:
            raise KeyError(f"Unknown model '{name}'. Choose from "
                           f"{list(baselines.STATISTICAL) + ['xgboost'] + list(SPECS)}")
        train.seed_everything(seed)
        return train.train_model(self._model(name), name, self.prepared, self.cfg, seed,
                                 self.run_dir(name, seed))

    def trained(self, name: str, seed: int) -> bool:
        if name in baselines.STATISTICAL:
            return True
        # train.json is written only after a run finishes.
        return (self.run_dir(name, seed) / "train.json").exists()

    def predict(self, name: str, seed: int, issue: np.ndarray):
        """(rain mm [S,N], uncalibrated probability [S,N], gate weights [S,R] or None)."""
        if name in baselines.STATISTICAL:
            rain, prob = baselines.statistical_forecast(name, self.prepared, issue)
            return rain, prob, None
        if name == "xgboost":
            rain, prob = baselines.predict_xgboost(self.prepared, issue, self.run_dir(name, seed))
            return rain, prob, None
        device = train.pick_device(self.cfg["train"]["device"])
        model = self._model(name).to(device)
        state = torch.load(self.run_dir(name, seed) / "checkpoint.pt", map_location=device,
                           weights_only=True)
        model.load_state_dict(state)
        return train.predict(model, self.prepared, issue, device, self.cfg["train"]["batch_size"])

    # ------------------------------------------------------------- evaluation
    def truth(self, split: str) -> dict:
        p = self.prepared
        issue = p.samples[split]
        target = issue + p.lead
        return {
            "issue_dates": p.dates[issue], "dates": p.dates[target], "rain": p.rain[target],
            "event": p.events[target], "clim_p": p.clim_p[target],
            "valid": np.isfinite(p.rain[target]), "regime": p.regime[issue],
            "transition": regimes.transition_flags(p.regime)[issue], "wind": p.wind[issue],
        }

    def _score(self, rain_hat, prob, truth, cutoff) -> dict:
        p, ev = self.prepared, self.cfg["evaluation"]
        valid, event, rain = truth["valid"], truth["event"], np.nan_to_num(truth["rain"])
        row, col = self.proc["row"], self.proc["col"]
        out = metrics.event_metrics(prob, event, truth["clim_p"], valid, cutoff)
        out.update(metrics.amount_metrics(rain_hat, rain, event, valid))
        for window in ev["fss_windows"]:
            out[f"fss_q95_w{window}"] = metrics.fss(prob >= cutoff, event, valid, row, col, window)
        mm = ev["fss_uniform_mm"]
        for window in ev["fss_windows"]:
            out[f"fss_{mm:g}mm_w{window}"] = metrics.fss(rain_hat > mm, rain > mm, valid, row, col, window)
        # Secondary thresholds are diagnostics of the amount forecast, not of the Q95 head.
        levels = {f"{v:g}mm": np.full(p.n_nodes, v) for v in self.cfg["events"]["fixed_mm"]}
        levels.update(p.extra_thresholds)
        for label, level in levels.items():
            table = metrics.contingency((rain_hat > level)[valid], (rain > level)[valid])
            out[f"amount_csi_{label}"] = table["csi"]
            out[f"events_{label}"] = table["tp"] + table["fn"]
        return out

    def _ensembles(self, names, split, cal_split, truth, cal) -> list[dict]:
        """Average probabilities and amounts over training seeds, then calibrate as usual."""
        p, rows = self.prepared, []
        for name in names:
            seeds = [s for s in self.seeds(name) if self.trained(name, s)]
            if len(seeds) < 2:
                continue
            cal_prob = np.mean([self.predict(name, s, p.samples[cal_split])[1] for s in seeds], axis=0)
            runs = [self.predict(name, s, p.samples[split]) for s in seeds]
            rain_hat = np.mean([r[0] for r in runs], axis=0)
            prob = np.mean([r[1] for r in runs], axis=0)
            params = calibration.fit_platt(cal_prob[cal["valid"]], cal["event"][cal["valid"]])
            cal_prob, prob = (calibration.apply_platt(v, params) for v in (cal_prob, prob))
            cutoff = calibration.best_cutoff(cal_prob[cal["valid"]], cal["event"][cal["valid"]])
            rows.append({"model": name, "members": len(seeds), **self._score(rain_hat, prob, truth, cutoff)})
        return rows

    def evaluate(self, split: str, unlock_test: bool = False) -> list[dict]:
        p = self.prepared
        if split == "test" and self.cfg["lock_test"]:
            if not unlock_test:
                raise PermissionError(
                    "The test split is locked (lock_test: true). Freeze the protocol, then pass "
                    "--unlock-test. Every access is logged to test_access.log.")
            self.out.mkdir(parents=True, exist_ok=True)
            with open(self.out / "test_access.log", "a", encoding="utf-8") as fh:
                fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} test split evaluated\n")
        if split not in p.samples or len(p.samples[split]) == 0:
            raise ValueError(f"Split '{split}' has no usable samples")
        cal_split = "cal" if len(p.samples.get("cal", [])) else "val"
        if cal_split != "cal":
            print("WARNING: no calibration split; calibrating on validation data")

        truth, cal = self.truth(split), self.truth(cal_split)
        folder = self.out / "eval" / split
        (folder / "predictions").mkdir(parents=True, exist_ok=True)
        for stale in (folder / "predictions").glob("*.npz"):
            stale.unlink()
        np.savez_compressed(folder / "truth.npz", **truth)

        rows, details = [], {}
        names = list(dict.fromkeys(["no_event", "climatology"] + self.cfg["models"]))
        for name in names:
            for seed in self.seeds(name):
                if not self.trained(name, seed):
                    print(f"WARNING: {name} seed {seed} has not been trained; skipped")
                    continue
                _, cal_prob, _ = self.predict(name, seed, p.samples[cal_split])
                rain_hat, raw, gates = self.predict(name, seed, p.samples[split])
                if name in ("no_event", "climatology"):  # references stay as they are
                    params = (1.0, 0.0)
                else:
                    params = calibration.fit_platt(cal_prob[cal["valid"]], cal["event"][cal["valid"]])
                cal_prob = calibration.apply_platt(cal_prob, params)
                prob = calibration.apply_platt(raw, params)
                cutoff = (0.5 if name == "no_event" else
                          calibration.best_cutoff(cal_prob[cal["valid"]], cal["event"][cal["valid"]]))
                scores = self._score(rain_hat, prob, truth, cutoff)
                ablation = SPECS[name].ablation_id if name in SPECS else name
                rows.append({"model": name, "id": ablation, "seed": seed, "split": split, **scores})
                details[f"{name}/seed{seed}"] = {
                    "platt": params,
                    "reliability": metrics.reliability(prob[truth["valid"]], truth["event"][truth["valid"]]),
                }
                extra = {} if gates is None else {"gates": gates}
                np.savez_compressed(folder / "predictions" / f"{name}__seed{seed}.npz",
                                    rain=rain_hat, prob=prob, prob_raw=raw, cutoff=cutoff, **extra)
                print(f"{name:22s} seed {seed}: PR-AUC {scores['pr_auc']:.3f}  BSS {scores['bss']:.3f}  "
                      f"CSI {scores['csi']:.3f}  MAE {scores['mae']:.2f} mm")

        write_csv(folder / "metrics_by_seed.csv", rows)
        summary = []
        for name in dict.fromkeys(r["model"] for r in rows):
            group = [r for r in rows if r["model"] == name]
            entry = {"model": name, "id": group[0]["id"], "seeds": len(group)}
            for key, value in group[0].items():
                if key in ("model", "id", "seed", "split"):
                    continue
                values = np.array([r[key] for r in group], dtype=float)
                finite = values[np.isfinite(values)]
                entry[key] = float(finite.mean()) if len(finite) else float("nan")
                if key in ("pr_auc", "bss", "brier", "csi", "mae"):
                    entry[f"{key}_seed_sd"] = float(finite.std(ddof=1)) if len(finite) > 1 else float("nan")
            summary.append(entry)
        write_csv(folder / "summary.csv", summary)
        (folder / "ensemble.csv").unlink(missing_ok=True)
        if self.cfg["evaluation"]["ensemble"]:
            write_csv(folder / "ensemble.csv", self._ensembles(names, split, cal_split, truth, cal))
        info = {"split": split, "calibration_split": cal_split, "data": p.meta,
                "graph_edges": int(len(self.graph.src)), "nodes": p.n_nodes, "runs": details}
        (folder / "details.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        return summary
