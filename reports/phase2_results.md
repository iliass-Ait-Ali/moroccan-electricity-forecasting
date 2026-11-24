# Phase 2 results — baselines, LightGBM, Chronos-2, intervals and peaks

*Written for: readers who want the outcome of the Phase 2 backtest without opening the notebook. All numbers are produced by `scripts/run_phase2.py` and analysed in `notebooks/02_baselines_models_backtest.ipynb`; the CSV files next to this report hold the full tables.*

## Protocol

* Forecast issued **every day at 00:00**, horizon **48 hourly steps**, three zones (zone-level demand of Tetouan, not national demand; unit assumed kW).
* **Weekly refits on expanding data; every training target lies strictly before the refit time** (31 refits checked). Tests also replace all data after the issue time by garbage and check that forecasts do not change.
* Blocks: warm-up 1 Jun–30 Aug (development, calibration history), **validation 1 Sep–30 Oct (all tuning and selection)**, **test 1 Nov–29 Dec (59 issue days, forecast once after `selection.json` was frozen)**.
* Models: three seasonal-naive rules; direct multi-horizon **LightGBM** (Optuna-tuned on validation; relative target; scenarios S0 calendar+history, S1 + weather observed up to issue time, S2 oracle weather — not deployable); **Chronos-2 zero-shot** (`amazon/chronos-2`; C0 target only, C1 + known-future calendar covariates, C2 + past temperature/humidity; context length chosen on validation).
* Selected on validation: `snaive_mean7`, `lgbm_S0`, `chronos2_C1` with an 8,192-hour context.

> **Note added in M4 (2026-11-24).** The test block was forecast once after the freeze and has since been *inspected* (notebook 02 section 7, Phase 3A, M3). The numbers below are unchanged and still valid, but Nov–Dec is now a used holdout. The same metric over the warm-up and validation blocks (the ordering Chronos-2 < LightGBM < seasonal naive holds in all three) is in [`m4_holdout_reporting.md`](m4_holdout_reporting.md).

## Test block (59 days × 48 h): WAPE %, 95 % day-block bootstrap interval

| Zone | Best baseline (`snaive_mean7`) | LightGBM `S0` | Chronos-2 `C1` |
|---|---|---|---|
| Zone 1 | 3.10 [2.79, 3.41] | 2.21 [2.03, 2.40] | **2.11** [1.92, 2.30] |
| Zone 2 | 4.71 [4.17, 5.26] | 2.80 [2.52, 3.09] | **2.55** [2.28, 2.86] |
| Zone 3 | 7.42 [5.75, 9.14] | 7.59 [5.87, 9.50] | **5.63** [4.46, 6.98] |
| **Mean of zones** | 5.08 | 4.20 | **3.43** |

* Both models beat the baseline by 1–2 percentage points in Zones 1–2 (paired intervals exclude 0). Chronos-2 beats LightGBM by 0.10 pp (Zone 1) and 0.25 pp (Zone 2): significant but small, and by 1.96 pp (CI 0.83–3.40) in Zone 3.
* **LightGBM is not better than the baseline in Zone 3** (paired CI −0.74 to +1.06 pp). Cause: Zone 3's irregular mid-November level (largest daily errors 28–35 % on 19–21 Nov, all over-forecasts).
* Error by step: Chronos-2 Zone 1 1.14 % (steps 1–6), 2.11 % (7–24), 2.29 % (25–48). The evening peak hours 18:00–21:00 are the *easiest* (1.5–2.5 % in Zones 1–2).

## Peaks (test)

| Metric | Zone 1 | Zone 2 | Zone 3 |
|---|---|---|---|
| Daily-peak magnitude error, Chronos-2 / LightGBM / baseline (MAPE %) | 1.9 / 2.2 / 2.8 | 2.0 / 2.7 / 4.1 | 4.0 / 4.9 / 4.7 |
| Peak hour exact, Chronos-2 (%) | 90 | 84 | 41 |
| Peak hour within ±1 h, Chronos-2 / LightGBM (%) | 100 / 99 | 98 / 95 | 63 / 73 |

High-load detection with training-period P95 thresholds is undefined for Zones 1 and 3 in November–December (no hour exceeds a summer-based threshold) — an annual percentile is a seasonal flag, not a peak alert.

## Prediction intervals (test)

| Method | 80 % coverage | 80 % width (% of load) | 95 % coverage | 95 % width |
|---|---|---|---|---|
| Chronos-2 native quantiles | 82.4 | 9.8 | 97.8 | 23.2 |
| Chronos-2 + rolling conformal | 81.6 | 9.8 | 94.8 | 20.9 |
| LightGBM + rolling conformal | 81.9 | 12.1 | 94.1 | 23.6 |
| LightGBM quantile regression | 81.5 | 14.6 | 94.1 | 29.9 |
| Best baseline + rolling conformal | 79.9 | 16.0 | 94.1 | 29.3 |

On validation the conformal intervals under-cover (77 % / 93 %) because the calibration window came from a different season; they have adapted by the test block.

## What did not help

* **Weather.** S1 does not improve either model; the oracle S2 helps only Zone 3, by 0.15 pp. Wind speed (a two-state artefact) was excluded.
* **Ramadan covariates:** ≤ 0.1 pp on Ramadan hours once a few Ramadan days are in the history. The end of Ramadan (Eid al-Fitr) is the hard moment (error up to 12–13 % for all but Chronos-2 with covariates).
* **A raw (non-relative) LightGBM target:** +0.36 pp on validation, mostly Zone 3 (a tree cannot output levels it has not seen).

## Limitations

One year of data (test = one 59-day regime; intervals reflect day-to-day, not year-to-year variation); validation and test are different seasons, so absolute errors are not comparable across blocks; Chronos-2's pretraining data are unknown; weather *forecasts* were not available (S1 uses observations); assumptions of Phase 1 (kW, naive file clock) remain.
