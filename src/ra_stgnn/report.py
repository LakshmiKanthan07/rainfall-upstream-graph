"""Tables and figures built from saved evaluation outputs (blueprint sections 12, 14-16, 20)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import metrics
from .experiment import write_csv
from .regimes import STATE_NAMES
from .splits import months_of, years_of


def _load(folder: Path):
    with np.load(folder / "truth.npz") as z:
        truth = {k: z[k] for k in z.files}
    runs: dict[str, list] = {}
    for path in sorted((folder / "predictions").glob("*.npz")):
        name = path.stem.split("__")[0]
        with np.load(path) as z:
            runs.setdefault(name, []).append({k: z[k] for k in z.files})
    return truth, runs


def bootstrap_table(exp, truth, runs) -> list[dict]:
    cfg = exp.cfg
    primary, contrast = cfg["primary_model"], cfg["primary_contrast"]
    if primary not in runs:
        return []
    rows = []
    for other in runs:
        if other in (primary, "no_event"):
            continue
        for block in cfg["evaluation"]["block_days"]:
            res = metrics.block_bootstrap(
                [r["prob"] for r in runs[primary]], [r["prob"] for r in runs[other]],
                truth["event"], truth["clim_p"], truth["valid"], truth["dates"],
                block, cfg["evaluation"]["bootstrap"])
            for metric in ("pr_auc", "bss"):
                rows.append({"comparison": f"{primary} - {other}", "primary_contrast": other == contrast,
                             "metric": metric, "block_days": block, "n_blocks": res["n_blocks"],
                             "difference": res[metric]["difference"],
                             "ci95_low": res[metric]["ci95"][0], "ci95_high": res[metric]["ci95"][1]})
    return rows


def strata_table(truth, runs) -> list[dict]:
    valid = truth["valid"]
    everything = np.ones(len(truth["dates"]), bool)
    years = years_of(truth["dates"])
    months = months_of(truth["dates"])
    subsets = [("all", "all", everything)]
    subsets += [("year", str(y), years == y) for y in np.unique(years)]
    subsets += [("month", str(m), months == m) for m in np.unique(months)]
    subsets += [("state", name, truth["regime"] == code) for code, name in STATE_NAMES.items()]
    subsets += [("transition", "yes", truth["transition"]), ("transition", "no", ~truth["transition"])]
    rows = []
    for kind, value, days in subsets:
        mask = valid & days[:, None]
        if not mask.any():
            continue
        for name, group in runs.items():
            if name == "no_event":
                continue
            scores = [metrics.event_metrics(r["prob"], truth["event"], truth["clim_p"], mask,
                                            float(r["cutoff"])) for r in group]
            row = {"stratum": kind, "value": value, "model": name, "days": int(days.sum()),
                   "n": scores[0]["n"], "n_events": scores[0]["n_events"],
                   "prevalence": scores[0]["prevalence"]}
            for key in ("pr_auc", "bss", "brier", "csi", "pod", "far"):
                values = [s[key] for s in scores if np.isfinite(s[key])]
                row[key] = float(np.mean(values)) if values else float("nan")
            rows.append(row)
    return rows


def _longest_run(flags: np.ndarray, dates: np.ndarray) -> int:
    best = current = 0
    for i, flag in enumerate(flags):
        contiguous = i > 0 and int((dates[i] - dates[i - 1]).astype(int)) == 1
        current = (current + 1 if contiguous and current else 1) if flag else 0
        best = max(best, current)
    return best


def event_inventory(exp) -> list[dict]:
    """Counts by split, year and state. Neighbouring grid-days are not independent events."""
    p, cfg = exp.prepared, exp.cfg
    levels = {"q95": p.thresholds}
    levels.update(p.extra_thresholds)
    levels.update({f"{v:g}mm": np.full(p.n_nodes, v) for v in cfg["events"]["fixed_mm"]})
    rows = []
    for split, issue in p.samples.items():
        target = issue + p.lead
        years = years_of(p.dates[target])
        for year in np.unique(years):
            for state in ["all", *STATE_NAMES.values()]:
                keep = years == year
                if state != "all":
                    code = next(c for c, n in STATE_NAMES.items() if n == state)
                    keep &= p.regime[issue] == code
                if not keep.any():
                    continue
                rain = p.rain[target[keep]]
                valid = np.isfinite(rain)
                n = int(valid.sum())
                wet = np.nan_to_num(rain) >= cfg["events"]["wet_mm"]
                row = {"split": split, "year": int(year), "state": state, "days": int(keep.sum()),
                       "node_days": n, "wet_node_days": int(wet.sum())}
                for label, level in levels.items():
                    hit = np.nan_to_num(rain, nan=-1.0) > level
                    footprint = hit.sum(axis=1)
                    row[f"{label}_node_days"] = int(hit.sum())
                    row[f"{label}_all_day_prevalence"] = hit.sum() / max(n, 1)
                    row[f"{label}_wet_day_prevalence"] = (hit & wet).sum() / max(wet.sum(), 1)
                    row[f"{label}_event_days"] = int((footprint > 0).sum())
                    row[f"{label}_max_footprint_nodes"] = int(footprint.max())
                    if state == "all":
                        row[f"{label}_longest_spell_days"] = _longest_run(footprint > 0, p.dates[target[keep]])
                rows.append(row)
    return rows


def shift_diagnostics(exp) -> list[dict]:
    """Describe each split so any later-period shift is measured, not assumed."""
    p, cfg = exp.prepared, exp.cfg
    rows = []
    for split, issue in p.samples.items():
        if len(issue) == 0:
            continue
        target = issue + p.lead
        rain = p.rain[target]
        values = rain[np.isfinite(rain)]
        wet = values[values >= cfg["events"]["wet_mm"]]
        row = {"split": split, "days": len(issue), "mean_rain_mm": float(values.mean()),
               "wet_day_frequency": float(len(wet) / len(values))}
        for q in (0.5, 0.9, 0.95, 0.99):
            row[f"wet_q{int(q * 100)}_mm"] = float(np.quantile(wet, q)) if len(wet) else float("nan")
        row["q95_exceedance_rate"] = float(p.events[target][np.isfinite(rain)].mean())
        for code, name in STATE_NAMES.items():
            row[f"occupancy_{name}"] = float(np.mean(p.regime[issue] == code))
        window = p.x[issue][..., p.atm_channels]
        for k, variable in enumerate(p.meta["variables"]):
            row[f"{variable}_standardised_mean"] = float(window[..., k].mean())
        rows.append(row)
    return rows


def select_cases(truth, run) -> list[tuple[str, int]]:
    """Rule fixed in advance: 3 largest observed footprints, worst false-alarm and worst miss day."""
    forecast = (run["prob"] >= run["cutoff"]) & truth["valid"]
    observed = truth["event"] & truth["valid"]
    cases: list[tuple[str, int]] = []
    chosen: set[int] = set()

    def take(label, scores, count):
        for t in np.argsort(-scores, kind="stable"):
            if count == 0 or scores[t] <= 0:
                break
            if int(t) not in chosen:
                chosen.add(int(t))
                cases.append((label, int(t)))
                count -= 1

    take("largest_footprint", observed.sum(axis=1), 3)
    take("high_false_alarm", (forecast & ~observed).sum(axis=1), 1)
    take("missed_event", (~forecast & observed).sum(axis=1), 1)
    return cases


# ------------------------------------------------------------------ figures
def _map(ax, exp, values, title, **kw):
    proc = exp.proc
    grid = np.full((len(proc["grid_lat"]), len(proc["grid_lon"])), np.nan)
    grid[proc["row"], proc["col"]] = values
    mesh = ax.pcolormesh(proc["grid_lon"], proc["grid_lat"], grid, shading="nearest", **kw)
    ax.set_title(title, fontsize=9)
    ax.set_aspect(1 / np.cos(np.deg2rad(proc["grid_lat"].mean())))
    plt.colorbar(mesh, ax=ax, shrink=0.8)
    return ax


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figures(exp, folder: Path, truth, runs):
    out = folder / "figures"
    out.mkdir(parents=True, exist_ok=True)
    p = exp.prepared

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    _map(axes[0], exp, exp.proc["elevation"], "Elevation (m)", cmap="terrain")
    _map(axes[1], exp, p.thresholds, "Training wet-day Q95 threshold (mm/day)", cmap="viridis")
    _save(fig, out / "study_region.png")

    fig, ax = plt.subplots(figsize=(10, 2.2))
    for i, (split, issue) in enumerate(p.samples.items()):
        if len(issue):
            days = p.dates[issue + p.lead].astype("datetime64[ms]").astype(object)
            ax.plot(days, np.full(len(days), i), "|", ms=14)
    ax.set_yticks(range(len(p.samples)), list(p.samples))
    ax.set_title("Chronological target dates per split", fontsize=9)
    _save(fig, out / "splits.png")

    shown = {n: g for n, g in runs.items() if n != "no_event"}
    valid = truth["valid"]
    event = truth["event"][valid].astype(float)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, group in shown.items():
        prob = group[0]["prob"][valid]
        order = np.argsort(-prob, kind="stable")
        ranked, hits = prob[order], event[order]
        ends = np.r_[np.nonzero(np.diff(ranked))[0], len(ranked) - 1]
        tp = np.cumsum(hits)[ends]
        if tp[-1] > 0:
            ax.step(np.r_[0, tp / tp[-1]], np.r_[1, tp / (ends + 1)], where="post", label=name, lw=1.2)
    ax.axhline(event.mean(), color="grey", ls=":", label=f"prevalence {event.mean():.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1), title="Precision-recall (first seed)")
    ax.legend(fontsize=7)
    _save(fig, out / "pr_curves.png")

    fig, (ax, counts) = plt.subplots(2, 1, figsize=(6, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], color="grey", ls=":")
    for name, group in shown.items():
        bins = metrics.reliability(group[0]["prob"][valid], event)
        x = [b["mean_probability"] for b in bins]
        ax.plot(x, [b["observed_frequency"] for b in bins], marker="o", ms=3, label=name, lw=1)
        counts.plot(x, [b["count"] for b in bins], marker="o", ms=3, lw=1)
    ax.set(ylabel="Observed frequency", title="Reliability (first seed)")
    ax.legend(fontsize=7)
    counts.set(xlabel="Forecast probability", ylabel="Count", yscale="log")
    _save(fig, out / "reliability.png")

    primary = exp.cfg["primary_model"]
    if primary not in runs:
        return
    run = runs[primary][0]
    if "gates" in run:
        fig, ax = plt.subplots(figsize=(10, 3))
        days = truth["issue_dates"].astype("datetime64[ms]").astype(object)
        for k in range(run["gates"].shape[1]):
            name = STATE_NAMES.get(k, f"expert {k}") if primary == "full" else f"expert {k}"
            ax.plot(days, run["gates"][:, k], marker=".", lw=1, label=name)
        ax.set(ylim=(0, 1), title="Issue-time gate weights (an interpretive aid, not a causal explanation)")
        ax.legend(fontsize=7)
        _save(fig, out / "gate_weights.png")

    rows = []
    for number, (label, t) in enumerate(select_cases(truth, run), 1):
        observed = np.where(truth["valid"][t], truth["rain"][t], np.nan)
        top = max(float(np.nanmax(observed)), float(run["rain"][t].max()), 1.0)
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        _map(axes[0, 0], exp, observed, "Observed rain (mm)", cmap="Blues", vmin=0, vmax=top)
        _map(axes[0, 1], exp, run["rain"][t], "Predicted rain (mm)", cmap="Blues", vmin=0, vmax=top)
        _map(axes[1, 0], exp, run["prob"][t], "P(rain > local Q95)", cmap="magma_r", vmin=0, vmax=1)
        speed = np.hypot(truth["wind"][t, :, 0], truth["wind"][t, :, 1])
        _map(axes[1, 1], exp, speed, "Issue-day 850 hPa wind (m/s)", cmap="viridis")
        step = max(1, len(speed) // 120)
        axes[1, 1].quiver(exp.proc["lon"][::step], exp.proc["lat"][::step],
                          truth["wind"][t, ::step, 0], truth["wind"][t, ::step, 1], color="white")
        fig.suptitle(f"{label}: issued {truth['issue_dates'][t]}, valid {truth['dates'][t]} ({primary})")
        _save(fig, out / f"case{number}_{label}.png")
        rows.append({"case": number, "rule": label, "issue_date": str(truth["issue_dates"][t]),
                     "valid_date": str(truth["dates"][t]),
                     "observed_event_nodes": int((truth["event"][t] & truth["valid"][t]).sum()),
                     "observed_peak_mm": float(np.nanmax(observed)),
                     "predicted_peak_mm": float(run["rain"][t].max())})
    write_csv(folder / "case_studies.csv", rows)


def results_markdown(exp, folder: Path, split: str, boot: list[dict], truth) -> str:
    import csv

    with open(folder / "summary.csv", encoding="utf-8") as fh:
        summary = list(csv.DictReader(fh))
    columns = ["pr_auc", "bss", "brier", "csi", "pod", "far", "fss_q95_w3", "mae", "rmse_extreme"]

    def fmt(v):
        try:
            return f"{float(v):.3f}" if np.isfinite(float(v)) else "n/a"
        except (TypeError, ValueError):
            return "n/a"

    valid = truth["valid"]
    lines = [f"# Results: {exp.cfg['name']} ({split} split)", "",
             f"Target days: {len(truth['dates'])} ({truth['dates'].min()} to {truth['dates'].max()}), "
             f"nodes: {exp.prepared.n_nodes}, event prevalence: "
             f"{truth['event'][valid].mean():.4f} ({int(truth['event'][valid].sum())} node-days).", "",
             "Values are means over training seeds. Pooled over grid-days, no area weighting.", "",
             "| model | id | seeds | " + " | ".join(columns) + " |",
             "|" + "---|" * (len(columns) + 3)]
    for row in summary:
        lines.append(f"| {row['model']} | {row['id']} | {row['seeds']} | "
                     + " | ".join(fmt(row.get(c)) for c in columns) + " |")
    if (folder / "ensemble.csv").exists():
        with open(folder / "ensemble.csv", encoding="utf-8") as fh:
            lines += ["", "## Seed ensembles", "", "| model | members | " + " | ".join(columns) + " |",
                      "|" + "---|" * (len(columns) + 2)]
            lines += [f"| {r['model']} | {r['members']} | " + " | ".join(fmt(r.get(c)) for c in columns) + " |"
                      for r in csv.DictReader(fh)]
    primary_rows = [r for r in boot if r["primary_contrast"]]
    if primary_rows:
        lines += ["", "## Primary contrast (paired block bootstrap, 95% interval)", "",
                  "| comparison | metric | block days | blocks | difference | interval |", "|---|---|---|---|---|---|"]
        for r in primary_rows:
            lines.append(f"| {r['comparison']} | {r['metric']} | {r['block_days']} | {r['n_blocks']} | "
                         f"{r['difference']:+.4f} | [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] |")
    lines += ["", "These are retrospective, reanalysis-conditioned hindcasts. They do not establish "
                  "operational skill, causal mechanisms or future-climate behaviour."]
    text = "\n".join(lines) + "\n"
    (folder / "results.md").write_text(text, encoding="utf-8")
    return text


def make_report(exp, split: str) -> Path:
    folder = exp.out / "eval" / split
    if not (folder / "truth.npz").exists():
        raise FileNotFoundError(f"No evaluation outputs in {folder}; run the evaluate step first")
    truth, runs = _load(folder)
    boot = bootstrap_table(exp, truth, runs)
    write_csv(folder / "bootstrap.csv", boot)
    write_csv(folder / "strata.csv", strata_table(truth, runs))
    # The inventory describes only the splits that have been opened so far.
    opened = {"train", "val", "cal", split}
    write_csv(folder / "event_inventory.csv", [r for r in event_inventory(exp) if r["split"] in opened])
    write_csv(folder / "shift_diagnostics.csv", [r for r in shift_diagnostics(exp) if r["split"] in opened])
    figures(exp, folder, truth, runs)
    results_markdown(exp, folder, split, boot, truth)
    return folder
