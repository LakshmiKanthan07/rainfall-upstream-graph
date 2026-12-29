"""Warning quality pooled over 2011-2015 and the two figures for the paper draft."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
YEARS = range(2011, 2016)
MODELS = [("Climatology", "up", "climatology"), ("Persistence", "up", "persistence"),
          ("XGBoost", "base", "xgboost"), ("XGBoost + upstream", "up", "xgboost"), ("GRU + upstream", "up", "gru"),
          ("Graph", "base", "dynamic"), ("Graph + upstream", "up", "dynamic")]


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


warnings, events = [], set()
for label, variant, model in MODELS:
    tp = fp = fn = 0.0
    for year in YEARS:
        table = rows(ROOT / "experiments" / f"rolling_{year}_{variant}" / "eval" / "test" / "summary.csv")
        r = next(r for r in table if r["model"] == model)
        tp, fp, fn = tp + float(r["tp"]), fp + float(r["fp"]), fn + float(r["fn"])
    events.add(round(tp + fn))
    warnings.append({"model": label, "caught_pct": 100 * tp / (tp + fn), "false_alarm_pct": 100 * fp / (tp + fp),
                     "csi": tp / (tp + fp + fn)})
assert len(events) == 1, events  # every model is scored on the same heavy-rain cases
print("heavy-rain cases:", events.pop())
for w in warnings:
    print(f"{w['model']:20s} caught {w['caught_pct']:.1f}%  false {w['false_alarm_pct']:.1f}%  CSI {w['csi']:.3f}")
with open(ROOT / "experiments" / "rolling" / "warnings.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(warnings[0]))
    writer.writeheader()
    writer.writerows(warnings)

out = ROOT / "docs" / "figures"
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": "#191919", "axes.labelcolor": "#191919", "savefig.dpi": 300})

scores = {(r["years"], r["model"]): float(r["pr_auc"]) for r in rows(ROOT / "experiments" / "rolling" / "scores.csv")}
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
x = np.arange(len(YEARS))
series = [("dynamic_up", "Graph + upstream", "#257de0"), ("dynamic_base", "Graph", "#f47230"),
          ("gru_up", "GRU + upstream (no graph)", "#00b894")]
for i, (key, label, colour) in enumerate(series):
    values = [scores[(str(y), key)] for y in YEARS]
    ax.bar(x + (i - 1) * 0.27, values, 0.25, label=label, color=colour)
ax.set_xticks(x, [str(y) for y in YEARS])
ax.set_ylabel("PR-AUC (higher is better)")
ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.savefig(out / "scores_by_year.png")

diffs = rows(ROOT / "experiments" / "rolling" / "comparisons.csv")
items = [("upstream", "Upstream inputs\n(graph model)"), ("xgboost upstream", "Upstream inputs\n(XGBoost)"),
         ("graph", "Graph vs GRU\n(both with upstream)")]
periods = ["2011-2015", "2011", "2012", "2013", "2014", "2015"]
fig, axes = plt.subplots(len(items), 2, figsize=(7, 6), sharex="col", sharey=True, layout="constrained")
for i, (question, title) in enumerate(items):
    for j, (metric, name) in enumerate((("pr_auc", "PR-AUC"), ("bss", "Brier skill"))):
        ax = axes[i, j]
        for y, period in enumerate(periods):
            r = next(r for r in diffs if (r["years"], r["block_days"], r["question"], r["metric"])
                     == (period, "7", question, metric))
            d, low, high = (float(r[k]) for k in ("difference", "ci95_low", "ci95_high"))
            ax.plot([low, high], [y, y], color="#257de0", lw=2)
            ax.plot(d, y, "D" if y == 0 else "o", color="#257de0", ms=8 if y == 0 else 6)
        ax.axvline(0, color="#666666", lw=1, ls="--")
        ax.set_yticks(range(len(periods)), ["All 5 years"] + periods[1:])
        ax.set_title(f"{title.replace(chr(10), ' ')}: {name}", fontsize=9)
        if i == len(items) - 1:
            ax.set_xlabel("Gain (right of dashed line)")
axes[0, 0].invert_yaxis()
fig.savefig(out / "gains.png")
