"""Score the average forecast of the five runs (and of three model types), 2011-2015. No retraining."""
import numpy as np

from rolling_report import ROOT, YEARS, block_bootstrap, load, pool, scores, write_csv

truth, runs = pool({y: load(y) for y in YEARS}, list(YEARS))
ensemble = {m: [np.mean(r, axis=0)] for m, r in runs.items()}
# equal weights, fixed in advance of scoring: nothing is fitted on the test years
ensemble["graph+gru+xgboost"] = [np.mean([ensemble[m][0] for m in ("dynamic_up", "gru_up", "xgboost_up")], axis=0)]
single, joined = scores(truth, runs), scores(truth, ensemble)
rows = [{"model": m, "pr_auc_single": single.get(m, ("", ""))[0], "pr_auc_average": a,
         "bss_single": single.get(m, ("", ""))[1], "bss_average": b} for m, (a, b) in joined.items()]
write_csv(ROOT / "experiments" / "rolling" / "ensemble_scores.csv", rows)
for m, (a, b) in joined.items():
    was = single.get(m)
    print(f"{m:18s} PR-AUC {was[0] if was else 0:.3f} -> {a:.3f}   BSS {was[1] if was else 0:.3f} -> {b:.3f}")
for what, a, b in (("upstream", "dynamic_up", "dynamic_base"), ("graph", "dynamic_up", "gru_up")):
    res = block_bootstrap(ensemble[a], ensemble[b], truth["event"], truth["clim_p"], truth["valid"], truth["dates"], 7, 2000)
    for k, v in res.items():
        if k in ("pr_auc", "bss"):
            print(f"{what:9s} {k:6s} {v['difference']:+.3f} ({v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f})")
