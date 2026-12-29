# Regime-conditioned spatio-temporal GNN for next-day extreme monsoon rainfall

> Latest results: the five-year test (2011-2015) is in `results/` and `docs/rolling_protocol.md`. The status notes below describe an earlier stage.

Implementation of `../Research_Blueprint.md`: forecast tomorrow's 24 h rainfall and the probability of
exceeding each cell's wet-day 95th percentile over Central India (18-26°N, 73-85°E).

**Status: the code is complete, tested and has run end to end on the real 2010 monsoon. There are no
scientific results yet:** one season is far too little data (see "What the 2010 pilot showed").

## Data: what you have and what is missing

| Item | State |
|---|---|
| ERA5 t2m, msl, sp, tcwv, May-Sep 2010, hourly | present, reads cleanly |
| ERA5 u/v/q at 850 hPa, May-Sep 2010, hourly | present, reads cleanly |
| ERA5 vertical velocity at 500 hPa (`w500`) | **missing** (the pilot drops it, the full study requires it) |
| IMD rainfall 2010 | present, reads cleanly (1,596 land points in the target box) |
| ERA5 and IMD for other years (1981-2024) | **missing** |

When downloading from IMD's page, choose a year first. Leaving the form on "Select" produces an empty
`RF25_indselect_rfp25.nc`.

## Run the pilot (one season, engineering check only)

From this folder, in PowerShell:

```powershell
python -m pip install -r requirements.txt
```

```powershell
python scripts/download_imd.py --years 2010 --out ../data
```

```powershell
python run.py all --config configs/pilot_2010.yaml
```

Outputs go to `experiments/pilot_2010/eval/test/`; start with `results.md`. With two months of training
data the numbers only show that the pipeline works. Do not quote them.

## What the 2010 pilot showed

Train June-July, test September (30 days, 3 seeds, `w500` absent).

- The pipeline works on real data.
- Neural models beat climatology only slightly (Brier skill about 0.03).
- The proposed model did **not** beat the generic dynamic graph (PR-AUC 0.091 against 0.094).
- **The regime idea was not tested.** No training day was in the "wet" state, so that branch got no
  supervision, and every test day was labelled neutral.
- The bootstrap intervals rest on 3 to 5 time blocks and should not be read as significance.

## Ten-year study and the Bay of Bengal predictors

`configs/medium_2005_2014.yaml` (train 2005-2010, tune 2011-2012, calibrate 2013, test 2014): the proposed
model ties the generic dynamic graph on 2014 (PR-AUC -0.008 [-0.024, +0.012], Brier skill +0.003 [-0.003, +0.008]).

`configs/upstream_2005_2014.yaml` adds each weather variable from 3 degrees east and 1 degree south
(`data.upstream`), the side monsoon lows arrive from. Generic dynamic graph, five-seed ensemble, change from the
ten-year baseline with 7-day block bootstrap 95% intervals (`scripts/upstream_check.py`):

| Years | PR-AUC | Change | Brier skill | Change |
|---|---|---|---|---|
| 2011-2012 | 0.162 to 0.189 | +0.027 [+0.008, +0.043] | 0.079 to 0.095 | +0.016 [+0.008, +0.024] |
| 2013 | 0.210 to 0.237 | +0.028 [+0.008, +0.044] | 0.100 to 0.119 | +0.019 [+0.008, +0.028] |

2011-2012 also chose the stopping epoch, so 2013 is the cleaner check. See the 2015 test below for
the unseen-year result. The proposed (regime)
model has not been trained with these predictors. Equal-weight blends of the trained models
(`scripts/blend_check.py`) gave no reliable gain.

### 2015: the unseen-year test (`scripts/score_2015.py`)

Trained models scored once on June-September 2015; nothing retrained or tuned. Change from baseline to upstream
inputs, 7-day block bootstrap 95% intervals:

| Model | PR-AUC | Change | Brier skill | Change |
|---|---|---|---|---|
| Generic dynamic graph (primary) | 0.212 to 0.220 | +0.009 [-0.022, +0.054] | 0.095 to 0.107 | +0.011 [-0.008, +0.031] |
| XGBoost (secondary) | 0.154 to 0.190 | +0.035 [+0.005, +0.074] | 0.068 to 0.090 | +0.022 [+0.004, +0.043] |

The primary comparison points the same way as on 2011-2013 but is **not clear** on this one season (with 14-day
blocks only the Brier gain excludes zero). The XGBoost gain is clear. 2015 is now used.

## Attempts to improve on the pilot

Each change was compared with the baseline on three expanding-window folds inside June-August (3 seeds,
proposed and generic dynamic model). September was not used to choose anything.

| Change | Brier skill vs baseline | PR-AUC vs baseline | Verdict |
|---|---|---|---|
| Vorticity and moisture-flux convergence predictors | -0.003 | -0.009 | not kept |
| Direct path from the latest day to the outputs | -0.001 | -0.003 | not kept |
| Outputs initialised at the training event rate | -0.006 | +0.001 | not kept |
| Smaller model (width 32, dropout 0.2) | +0.002 | -0.003 | not kept |
| Late May added as training days | -0.002 | +0.002 | not kept |

(Differences are for the proposed model.) None is a reliable gain, so the default model is unchanged. All
remain available as config switches (`data.variables`, `model.skip_issue_day`, `model.init_base_rate`,
`model.hidden`, `time.extra_train`) and are worth retesting with several years.

**Averaging five training seeds does help** the probability scores a little. September, proposed model:
PR-AUC 0.092 to 0.096, Brier skill 0.031 to 0.034. The generic dynamic graph gains as much (0.095, 0.035),
so the two remain tied. Detection at a fixed cutoff got worse for the proposed ensemble (CSI 0.073 to
0.038), because a cutoff chosen on 13 calibration days is unstable.

```powershell
python run.py all --config configs/pilot_2010_ensemble.yaml
```

The comparison is `python scripts/cross_validate.py --config configs/pilot_2010.yaml`.
`python scripts/check_date_alignment.py` supports the 03 UTC date convention: humidity and moisture
convergence correlate best with the IMD dates at zero shift.

## Next step: ten years of data

`configs/medium_2005_2014.yaml` is ready once IMD rainfall and ERA5 (including `w500`) for 2005-2014 are
in `../data`.

## Run the full study

1. Create a free Copernicus CDS account, accept the ERA5 terms and put your key in `~/.cdsapirc`.
2. Download (resumable; large, so check one year first). Add `--dry-run` to see the requests.

```powershell
python scripts/download_imd.py --years 1981-2024 --out ../data
```

```powershell
python scripts/download_era5.py --years 1981-2024 --out ../data
```

3. Preprocess, train, and tune on validation only:

```powershell
python run.py preprocess --config configs/full_1981_2024.yaml
```

```powershell
python run.py train --config configs/full_1981_2024.yaml --resume
```

```powershell
python run.py evaluate --config configs/full_1981_2024.yaml --split val
```

4. Once the protocol is frozen, open the 2019-2024 holdout. Each access is logged to `test_access.log`.

```powershell
python run.py evaluate --config configs/full_1981_2024.yaml --split test --unlock-test
```

```powershell
python run.py report --config configs/full_1981_2024.yaml --split test
```

Rough cost on the RTX 5060 laptop GPU, extrapolated from a short timing run, not measured: tens of
seconds per epoch, so the 16 models x 5 seeds take on the order of one to two days. The bootstrap on the
full test set can add an hour or more; lower `evaluation.bootstrap` while iterating.

## Models

| Config name | ID | What it is |
|---|---|---|
| `climatology`, `persistence`, `no_event` | B0, B1 | statistical references |
| `xgboost`, `gru` | B2 | non-graph baselines |
| `convlstm` | B3 | gridded baseline |
| `adaptive_graph` | B4 | compact Graph WaveNet-style learned adjacency (not the published code) |
| `fixed` | A0 | distance-weighted graph |
| `dynamic` | A1 | input-dependent edges, no regime (**primary contrast**) |
| `dynamic_regfeat` | A2 | A1 plus regime context as input features |
| `full` | FULL | three regime branches with a weakly supervised soft gate |
| `no_wind`, `uniform_gate`, `latent_moe`, `no_supervision`, `rain_only` | A3-A7 | ablations |
| `weighted_loss`, `focal_loss` | A8 | event-loss alternatives |
| `capacity_shared` | A9 | single branch widened to FULL's parameter count |
| `full_shared_messages` | FULL-S | lighter variant: branches share message weights |

## Choices made where the blueprint left room (please review with your supervisor)

- **Day labels.** Day D is the 24 h ending 03 UTC on D, for both IMD labels and ERA5 means. Inputs use
  days up to D; the target is D+1. **Verify the label convention on the downloaded IMD file.**
- **Elevation** is estimated from surface and sea-level pressure because no orography file was supplied.
  A downloaded `era5_orography.nc` replaces it automatically.
- **Extra graph edges** are the nodes within 300 km with the highest training-period rainfall correlation.
- **Wind alignment** uses the issue-day mean 850 hPa wind at the source node.
- **One event head (Q95).** Q99 and the 64.5 / 115.6 / 204.5 mm levels are scored from the amount forecast.
- **Calibration** is one pooled logistic fit on the calibration split; the cutoff maximises CSI there.
- **Scores** pool grid-days without area weighting. The regime rainfall index is area weighted.
- **Early stopping** uses validation Brier skill.

## Not included

Literature audit, mentor review, IMERG cross-product check, other-region transfer, NWP/reforecast
comparison, climate projections, and the manuscript text (`manuscript/` holds an outline with empty tables).

## Tests

```powershell
python -m pytest -q -p no:dash
```

They cover the 03 UTC window, no future leakage into inputs, gates or edges, training-only statistics,
units, masks, split overlap, wind direction, one-batch overfit, a shuffled-target control, metric
definitions, the test lock, and an end-to-end run of every model on synthetic data. The IMD reader has also been run
on the real 2010 file. (`-p no:dash` skips an unrelated pytest plugin installed on this machine.)

## Layout

`src/ra_stgnn/` library · `configs/` experiments · `scripts/` downloads · `tests/` ·
`data_manifests/` checksums and requests · `experiments/` outputs. Raw data stays in `../data`.
