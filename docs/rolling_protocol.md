# Five-year test plan (written 2026-12-27, before any of these runs)

## Question
What improves next-day extreme-rainfall forecasts over Central India: weather from the
Bay of Bengal side ("upstream"), a graph structure, or wet/dry regime switching?

## Design
For each test year Y in 2011-2015: train 2005..Y-3, stop training on Y-2, calibrate on
Y-1, test on Y. Five seeds per neural model and XGBoost. Settings are those already in the
code; nothing is tuned during or after this test.

Models: climatology, persistence, and with upstream inputs: XGBoost, GRU (no graph),
graph ("dynamic"), regime switching ("full"). Without upstream: XGBoost, graph.

## Main comparisons (pooled 2011-2015; PR-AUC and Brier skill score)
1. Upstream:          graph with upstream  - graph without
2. Graph structure:   graph with upstream  - GRU with upstream
3. Regime switching:  full with upstream   - graph with upstream

Secondary: XGBoost with - without upstream; graph - XGBoost (both with upstream).

Paired block bootstrap, 95% range, 7-day blocks (main) and 14-day blocks (check),
2000 replicates, blocks never cross a season. "Clear" means the 7-day range excludes zero.
Per-year differences are also reported.

## Known limits, stated in advance
- These years are not untouched. The upstream idea was chosen using 2011-2013 scores, and
  2014 and 2015 have been scored before. Comparison 1 is therefore likely optimistic;
  2014-2015 are also reported on their own.
- Early test years have little training data (2011: four seasons).
- Three main comparisons, no correction for testing several.
- Inputs are reanalysis, so this is a hindcast, not a live forecast.
