"""Pool the five rolling-origin test years and compare models (docs/rolling_protocol.md)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ra_stgnn.experiment import write_csv  # noqa: E402
from ra_stgnn.metrics import average_precision, block_bootstrap  # noqa: E402

YEARS = range(2011, 2016)
MODELS = {"climatology": "up", "persistence": "up", "gru_up": "up", "dynamic_up": "up", "full_up": "up",
          "xgboost_up": "up", "dynamic_base": "base", "xgboost_base": "base"}
COMPARISONS = [("upstream", "dynamic_up", "dynamic_base", True), ("graph", "dynamic_up", "gru_up", True),
               ("regime", "full_up", "dynamic_up", True), ("xgboost upstream", "xgboost_up", "xgboost_base", False),
               ("graph vs xgboost", "dynamic_up", "xgboost_up", False)]


def load(year):
    truth, runs = {}, {}
    for model, variant in MODELS.items():
        folder = ROOT / "experiments" / f"rolling_{year}_{variant}" / "eval" / "test"
        t = dict(np.load(folder / "truth.npz", allow_pickle=True))
        if truth:  # both input variants must be scored against identical observations
            for key in ("dates", "event", "valid", "clim_p"):
                assert np.array_equal(t[key], truth[key], equal_nan=key == "clim_p"), (year, model, key)
        truth = truth or t
        name = model.rsplit("_", 1)[0] if model.endswith(("_up", "_base")) else model
        files = sorted((folder / "predictions").glob(f"{name}__seed*.npz"))
        assert len(files) == (1 if model in ("climatology", "persistence") else 5), (year, model, len(files))
        runs[model] = [np.load(f)["prob"] for f in files]
    assert len(truth["dates"]) == 122, (year, len(truth["dates"]))  # a full June-September season
    return truth, runs


def pool(data, years):
    truth = {k: np.concatenate([data[y][0][k] for y in years]) for k in ("dates", "event", "valid", "clim_p")}
    n = len(data[years[0]][1]["dynamic_up"])
    runs = {m: [np.concatenate([data[y][1][m][s] for y in years]) for s in range(len(data[years[0]][1][m]))]
            for m in MODELS}
    assert n == 5
    return truth, runs


def scores(truth, runs):
    v, e = truth["valid"], truth["event"][truth["valid"]].astype(float)
    ref = np.mean((truth["clim_p"][v] - e) ** 2)
    return {m: (float(np.mean([average_precision(p[v], e) for p in r])),
                float(np.mean([1 - np.mean((p[v] - e) ** 2) / ref for p in r]))) for m, r in runs.items()}


def main():
    data = {y: load(y) for y in YEARS}
    subsets = {"2011-2015": list(YEARS), "2014-2015": [2014, 2015], **{str(y): [y] for y in YEARS}}
    score_rows, jobs = [], []
    for label, years in subsets.items():
        truth, runs = pool(data, years)
        table = scores(truth, runs)
        score_rows += [{"years": label, "model": m, "pr_auc": a, "bss": b} for m, (a, b) in table.items()]
        for block in ((7, 14) if len(years) > 1 else (7,)):
            for what, a, b, main_one in COMPARISONS:
                meta = {"years": label, "block_days": block, "question": what, "main": main_one,
                        "comparison": f"{a} - {b}"}
                jobs.append((meta, (runs[a], runs[b], truth["event"], truth["clim_p"], truth["valid"],
                                    truth["dates"], block, 2000)))
    out = ROOT / "experiments" / "rolling"
    write_csv(out / "scores.csv", score_rows)
    for r in score_rows:
        print(f"{r['years']:10s} {r['model']:13s} PR-AUC {r['pr_auc']:.3f}  BSS {r['bss']:.3f}", flush=True)
    # each comparison is independent and seeded, so running them side by side gives the same numbers
    diff_rows = []
    with ProcessPoolExecutor(max_workers=3) as ex:  # shortcut: 6 workers ran out of memory here
        results = ex.map(block_bootstrap, *zip(*[args for _, args in jobs]))
        for (meta, _), res in zip(jobs, results):
            diff_rows += [{**meta, "metric": metric, "difference": res[metric]["difference"],
                           "ci95_low": res[metric]["ci95"][0], "ci95_high": res[metric]["ci95"][1]}
                          for metric in ("pr_auc", "bss")]
            write_csv(out / "comparisons.csv", diff_rows)  # saved as we go
            print(f"finished {len(diff_rows) // 2}/{len(jobs)}", flush=True)
    for r in diff_rows:
        if r["block_days"] == 7:
            print(f"{r['years']:10s} {r['question']:17s} {r['metric']:6s} {r['difference']:+.4f} "
                  f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]")


if __name__ == "__main__":
    main()
