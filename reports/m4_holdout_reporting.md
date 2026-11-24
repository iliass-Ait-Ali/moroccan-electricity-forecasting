# M4 - holdout status and accuracy over all three backtest blocks (2026-11-24)

*Written for: a reviewer or interviewer who sees the 3.43 % / 4.20 % / 5.08 % headline and asks "is that one lucky 59-day window, and was the test set really untouched?"*

## 1. Status of the test block (unchanged numbers, clarified label)

| Step | When | What touched the Nov-Dec block |
|---|---|---|
| Model choices frozen | Phase 2, before any test forecast | `reports/phase2/selection.json` (validation scores only); LightGBM parameters `best_lgbm_params.json`; Chronos-2 context `chronos_context.json` |
| One-shot test forecasts | Phase 2, `run_phase2.py ... --include-test` | the frozen models forecast the 59 test days once; nothing was re-run afterwards |
| Inspection after the freeze | notebook 02 (section 7, error analysis), Phase 3A (audit, Zone 3 diagnostics, peak-alert evaluation), M3 (reproduction) | errors were examined in detail; **no model, parameter or selection was changed as a result** (the 19 frozen SHA-256 hashes still match) |

**Consequence.** The test block still supports the reported numbers, because they were produced before anyone looked at them. It is no longer a *clean* holdout for anything new: any future model change chosen while looking at Nov-Dec results must be labelled "selected on seen data" or evaluated on new data. M5-M8 of this project respect that: none of them chooses a model or parameter.

## 2. Secondary table: the same metric on every block

Mean over the three zones of the zone WAPE (%), the same statistic as the headline. Daily issues at 00:00, 48 hourly steps, weekly refits with purging, identical code in every block.

| Model | Warm-up, 91 days (1 Jun - 30 Aug) | Validation, 60 days (1 Sep - 30 Oct) | **Test, 59 days (1 Nov - 29 Dec), headline** |
|---|---|---|---|
| Chronos-2 `C1`, 8,192 h context (selected) | 3.30 | 3.88 | **3.43** |
| LightGBM `S0` (selected) | 4.17 | 4.16 | **4.20** |
| Seasonal naive, mean of 7 days (selected baseline) | 5.42 | 5.37 | **5.08** |
| *Other stored variants, for context* | | | |
| Chronos-2 `C2` (+ past weather) | 3.32 | 3.91 | 3.50 |
| Chronos-2 `C0` (target only) | 3.54 | 4.05 | 3.62 |
| LightGBM `S1` (+ weather up to issue time) | 4.21 | 4.27 | 4.23 |
| LightGBM `S2` (oracle weather, not deployable) | 4.18 | 4.25 | 4.16 |
| LightGBM `S0` without Ramadan features | 4.25 | 4.18 | 4.26 |
| LightGBM `S0`, raw instead of relative target | 4.85 | 4.52 | 4.54 |
| Seasonal naive, same hour yesterday | 4.91 | 5.62 | 5.19 |
| Seasonal naive, same hour last week | 6.84 | 6.98 | 5.88 |

Per zone: [`m4/wape_by_block_zone.csv`](m4/wape_by_block_zone.csv). Mean of zones: [`m4/wape_by_block_mean_of_zones.csv`](m4/wape_by_block_mean_of_zones.csv). Produced by `python scripts/report_all_blocks.py` (reads the stored forecasts, writes only `reports/m4/`).

**Checks.** `tests/test_reporting.py` asserts that the test column equals the frozen `reports/phase2/test_mean_wape.csv` (relative tolerance 1e-12) and the validation column equals the frozen `selection.json` (rounded to 5 decimals there), and that the stored M4 tables are current.

## 3. How to read it

* **The ordering of the three selected models is the same in all three blocks** (Chronos-2 < LightGBM < seasonal naive; [`m4/rank_of_primary_models_by_block.csv`](m4/rank_of_primary_models_by_block.csv)). The test headline is therefore not an artefact of one favourable window: the warm-up block covers summer, the end of Ramadan, Eid al-Fitr and Eid al-Adha's run-up; validation covers September-October; test covers November-December.
* **The gap is stable in size.** Chronos-2 minus LightGBM: -0.87 pp (warm-up), -0.28 pp (validation), -0.77 pp (test). LightGBM minus the selected baseline: -1.24, -1.21, -0.88 pp.
* **The warm-up and validation scores are not independent evidence of the same strength as the test score.**
  * *Validation* was used to tune LightGBM (Optuna, 40 trials) and to choose the Chronos-2 mode and context length, so the selected variants are optimistic there by construction.
  * *Warm-up* had no selection on it, but the run log (`reports/phase2/run.log`) shows that the `tune` stage and the Chronos-2 context search ran **before** the warm-up forecasts were produced. Warm-up forecasts of the tuned models therefore use settings chosen on later data (the forecasts themselves still use only data before each issue time). This is a mild optimism, not leakage of target values.
  * Chronos-2's 8,192-hour context is truncated by the start of the data: an issue on 1 June can see only about 3,600 hours of history, so the warm-up block runs Chronos-2 with less context than the test block.
* **Block-to-block differences are not significance tests.** Each block is one season of one year; with overlapping 48-hour forecasts, differences of a few tenths of a point between blocks are within the dependence-aware uncertainty reported in Phase 3A (`reports/phase3a/tables/audit_model_comparison.csv`).
* **The baseline choice is block-sensitive.** On warm-up, "same hour yesterday" (4.91 %) beats the selected "mean of 7 days" (5.42 %); the selection was made on validation, where the order is reversed, and was not revisited.
* **Pooling the three blocks into one number is deliberately not reported**, because the blocks played different roles (development, selection, holdout).

## 4. What did not change

No forecast, selection, parameter or frozen hash changed; `reports/phase2/*` is untouched. The headline remains the test block.
