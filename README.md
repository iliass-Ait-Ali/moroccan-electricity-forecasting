# Moroccan Electricity Load Forecasting & Peak Demand Analytics

A reproducible **historical backtest** of 48-hour-ahead electricity-demand forecasts for three distribution zones of
Tetouan (northern Morocco) in 2017, with prediction intervals, peak-demand analytics, a statistical audit of the
evaluation, and a Streamlit dashboard that **replays** the stored results.

> **What this is not.** It is not a production forecasting system and it does not forecast 2026. The dashboard replays
> stored 2017 backtest outputs. Since M6 a validated `forecast()` function can run the frozen models on new hourly input
> (same clock and units, dates inside the verified holiday calendar), but no trained model is saved and no service runs it.
> The data are three zones of one city for one year, **not national Moroccan demand**.

## Status

| Phase | Content | Status |
|---|---|---|
| 1 | Data understanding, data quality, hourly dataset, EDA, forecasting-problem definition | done |
| 2 | Seasonal-naive baselines, LightGBM, Chronos-2 (zero-shot), rolling-origin backtest, prediction intervals, peak metrics | done |
| 3A | Audit of the backtest, Zone 3 diagnostics, pre-registered peak-alert policies, six-page Streamlit replay app | done |
| M1 | Clean installation, packaging, documentation, local git repository | done (see [Installation](#installation)) |
| M2 | Notebook 03 repaired and re-executed from a clean kernel; MIT licence for the original code | done (see [Notebooks](#notebooks)) |
| M3 | Reproduction spot check: stored forecasts recomputed and compared | done (see [Reproducibility](#reproducibility-and-quality-controls)) |
| M4 | Holdout status clarified; same metric reported on warm-up, validation and test | done (see [Results](#results)) |
| M5 | One config module for periods, horizon, zones and paths; calendar refuses dates it does not know | done (see [Reproducibility](#reproducibility-and-quality-controls)) |
| M6 | `forecast()` entry point for new input, with validation, an explicit gap policy and parity with the backtest | done (see [Forecasting new input](#forecasting-new-input-m6)) |
| M7 | Explainability of LightGBM (grouped permutation importance, TreeSHAP by family and step) and a dashboard page | done (see [Explainability](#explainability-m7)) |
| M8 | One forecast past the end of the data (issued 31 Dec 2017 00:00), clearly labelled **not evaluated**, on its own dashboard page | done (see [Dashboard](#dashboard-eight-pages)) |
| M9 | Dashboard Docker image, GitHub Actions CI (tests, notebooks, image), architecture document | done (see [Docker and CI](#docker-and-ci-m9)) |
| M10 | Audit (no modelling) of the public Moroccan smart-meter dataset: checksums, format, clock, gaps, outages, comparability | done (see [Second dataset](#second-dataset-moroccan-smart-meters-m10-audit-only)) |
| Not done | Saved models / a forecasting service, weather-forecast input, CI actually run on GitHub (no remote yet), any modelling of the smart-meter data | open, see [Known issues](#known-issues-and-open-work) |

## Scope, honesty and caveats

* **Zone-level, one city, one year.** Every "peak" here is an hourly-average peak of one Tetouan zone in 2017.
* **Assumptions.** The UCI page gives no units and no time zone. Power is *assumed* to be kW; the file clock is a continuous fixed-offset
  clock (about UTC+1) that shows no trace of Morocco's four 2017 clock changes (notebook 01, section 5.4; [`reports/data_quality_report.md`](reports/data_quality_report.md)).
* **One year.** Annual seasonality, Ramadan and each Eid occur once, so their effects are exploratory. The test block is
  one 59-day regime (1 Nov - 29 Dec 2017).
* **The Nov-Dec 2017 holdout has already been inspected.** The test block was forecast once, after the model choices were frozen on
  validation data (`reports/phase2/selection.json`). It was then examined again in notebook 02 (error analysis, section 7) and throughout
  Phase 3A (audit, Zone 3 diagnostics, peak-alert evaluation). It is therefore a *used* holdout: it supports the reported numbers, but it
  must not be used to choose or tune anything new without being relabelled as seen data.
* **Chronos-2 pretraining caveat.** Chronos-2 is used zero-shot; nothing is fitted on this dataset. Its model card (read 2026-11-03) names the pretraining
  sources only at the level of "a subset of the Chronos Datasets, a subset of GIFT-Eval Pretrain, and synthetic data"; this project has **not checked**
  whether the UCI Tetouan series, or data derived from it, is among them. The zero-shot numbers may therefore be optimistic, and the "champion" label is provisional.
* **Replay is not production.** The weekly refits in the backtest use only data before each refit time, but the saved artefacts are forecasts,
  not deployable models, and weather *forecasts* were never available (the weather scenario uses observed weather).
* **Holiday and Ramadan dates cover 31 Dec 2016 - 31 Jan 2018 only**, taken from press sources (listed in `src/moroccan_energy/calendar_features.py`; January 2018 has only
  the two fixed holidays). Since M5 any date outside that window raises `CalendarCoverageError` in the calendar, feature and Chronos-2 covariate code instead of silently
  receiving "no holiday".
* **Licence.** The original code and documentation are released under the [MIT licence](LICENSE) (Copyright (c) 2026 Iliass Ait Ali). This does **not** cover
  third-party material: the UCI dataset (CC BY 4.0, attribution required, per the UCI page), the Chronos-2 weights (declared Apache-2.0 on their model page; none are
  stored here) and the data files derived from the dataset (hourly CSV, forecast files, tables, figures), which stay under the dataset's terms.
  Details and the review of the tracked artefacts: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Installation

Tested on Python 3.13.0 / Windows 11 (the only combination run; `requires-python >= 3.11` is declared but not tested on 3.11 or 3.12, nor on Linux or macOS).
The packaging metadata is [`pyproject.toml`](pyproject.toml); the requirements files only point to it.

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# Linux / macOS:  source .venv/bin/activate
python -m pip install -r requirements.txt      # = pip install -e ".[app,forecast,test]"
python -m pytest -q
streamlit run app/streamlit_app.py
```

`requirements.txt` is the **light** environment: NumPy, pandas, SciPy, tzdata, Streamlit, Plotly, LightGBM, scikit-learn and pytest. It runs the
dashboard and the whole test suite and does **not** install PyTorch or Chronos-2.

| Extra (`pip install -e ".[extra]"`) | Packages | Needed for |
|---|---|---|
| `app` | streamlit, plotly | dashboard |
| `forecast` | lightgbm, scikit-learn | `models.py` / `backtest.py`, and therefore the tests |
| `test` | pytest | tests |
| `research` | optuna, torch, chronos-forecasting | re-running Phase 2 (tuning, Chronos-2 inference) |
| `notebooks` | matplotlib, seaborn, statsmodels, jupyter, nbconvert, ... | executing the notebooks |
| `screenshots` | selenium | `scripts/capture_screenshots.py` only |

The **heavy** environment (`pip install -r requirements-research.txt`) adds PyTorch and downloads the `amazon/chronos-2` weights (about 0.5 GB) on first use.

**Raw data.** The raw CSV is git-ignored (`data/raw/`). Three tests (real-data checks) are skipped without it; fetch and verify it with
`python -m moroccan_energy.data_loader` (downloads from UCI and refuses to continue on a SHA-256 mismatch). The dashboard does not need it:
it reads the tracked `data/processed/` files.

Dependency ranges are open-ended within a major version, so a later install may resolve newer packages than those tested. The exact versions of the verified environment are recorded in
[`requirements-tested-clean-env.txt`](requirements-tested-clean-env.txt) (a record, not a constraint file). By default Streamlit listens on all network interfaces; add `--server.address 127.0.0.1` to keep the dashboard local.

Result of the commands above in a fresh virtual environment (no system site-packages) on a fresh `git clone`: see [Verification of this installation](#verification-of-this-installation).

## Docker and CI (M9)

```bash
docker build -t moroccan-energy-dashboard .
docker run --rm -p 8501:8501 moroccan-energy-dashboard        # open http://localhost:8501
```

The image contains only the dashboard and what it reads (Python 3.13-slim, light dependencies pinned to `requirements-tested-clean-env.txt`, non-root user, health check).
It has no PyTorch, weights, raw data, notebooks or tests. Verified locally (Docker 29.8.1): the build succeeds, `/_stcore/health` returns 200, and all eight pages render with no error (1.37 GB image).

`.github/workflows/ci.yml` defines three jobs: `pytest` on Python 3.11 and 3.13 in the light environment (raw data downloaded and checksum-verified if UCI is reachable), followed by a check that the
test run left the frozen artefacts unchanged; a notebook job (every code cell parsed, notebook 03 executed from a clean kernel by `scripts/check_notebooks.py`); and a Docker build plus health check.
**The workflow has not run on GitHub yet**: the repository has no remote. Its steps were run locally (see [Verification](#verification-of-this-installation)).

Architecture, time-discipline rules and where each is tested: [`docs/architecture.md`](docs/architecture.md).

## Run

```bash
streamlit run app/streamlit_app.py                       # dashboard (replay of stored results)
python -m pytest -q                                      # 198 tests (1 needs the research extra, 4 need downloaded raw data; they skip otherwise)
python scripts/check_reproduction.py --stage baselines lgbm   # recompute part of the stored forecasts and compare (read-only, about 20 s)
python -m moroccan_energy.data_loader                    # download + verify the raw UCI file
python scripts/run_phase3a.py --stage audit diagnostics peaks   # regenerates (overwrites) reports/phase3a/tables/*.csv from the stored forecasts; no training
```

Phase 2 reproduction (about one hour on 9 CPU threads plus one GPU; the `tune` and `chronos` stages need the heavy environment; **every stage overwrites stored forecast or report files and would
change the frozen checksums** - do not run it on this working copy without a backup):

```bash
python scripts/run_phase2.py --stage baselines tune lgbm chronos      # warm-up + validation only
python scripts/run_phase2.py --stage select quantiles                 # choices frozen from VALIDATION scores
python scripts/run_phase2.py --stage lgbm quantiles chronos --include-test   # the one-shot test forecasts
python scripts/run_phase2.py --stage intervals
```

Without `--include-test` no fitted model forecasts the test block (only the fit-free seasonal-naive rules do). A full re-run of these stages (including the Optuna tuning)
has **not** been performed. Instead, `scripts/check_reproduction.py` recomputes a subset and compares it with the stored files without overwriting anything:
see [`reports/reproduction_check.md`](reports/reproduction_check.md) for what was and was not covered. The Chronos-2 stage needs the heavy environment and the cached weights.

## Forecasting new input (M6)

`moroccan_energy.forecast.forecast(history, zone, issue_time, model)` runs one of the three frozen models on a user-supplied hourly history
(`"snaive_mean7"`, `"lgbm_S0"`, or `"chronos2_C1"`, which needs the `research` extra and cached weights). It validates the input first and raises
`ForecastInputError` with the reason. It rejects:

* a non-datetime, timezone-aware, unsorted or duplicated index, timestamps not on the hour, non-numeric, infinite, zero or negative values;
* any observation at or after the issue time (rejected, not dropped: using it would be leakage), a history that does not end at `issue_time - 1h`, and an issue time other than 00:00 (the only hour evaluated);
* too little history (216 h for the baseline and Chronos-2, 28 days for LightGBM) and target dates outside the verified holiday calendar (`CalendarCoverageError`).

**Gap policy.** Missing hours and NaN values are gaps. The default `gap_policy="raise"` rejects them. `"interpolate"` fills gaps of at most `max_gap_hours` (default 2) linearly and rejects longer gaps or gaps at either end of the history.
What was filled is reported in `result.attrs["input_report"]`.

**Parity.** For the refit day 1 Nov 2017, `forecast()` reproduces the stored backtest: baseline and LightGBM to 1e-12 relative (the LightGBM model is trained on the same 169,368 rows as the original refit),
Chronos-2 to 1e-6 relative (one item instead of a batch on the GPU; the M3 tolerance is 1e-3). Tests: `tests/test_forecast_validation.py` (23 tests: every invalid input, the gap policy, parity).

```bash
python -m moroccan_energy.forecast --zone zone_1 --issue 2017-11-01 --model lgbm_S0      # history = stored hourly file, cut at the issue time
python -m moroccan_energy.forecast --zone zone_3 --issue 2017-12-01 --model snaive_mean7 --history my_hourly.csv --gap-policy interpolate --out fc.csv
```

This makes the models usable on new data on the same clock and in the same units. It is still not a production service: there is no saved model (LightGBM is refitted on each call, about 6 s),
no weather forecast input, and no monitoring.

## Notebooks

| Notebook | Reads | Needs | Status |
|---|---|---|---|
| `01_data_understanding_eda.ipynb` | raw UCI file | `notebooks` extra (includes statsmodels) | executed by the author in Phase 1; **not re-executed** in M1 or M2 |
| `02_baselines_models_backtest.ipynb` | stored forecasts | `notebooks` extra | executed by the author in Phase 2; **not re-executed** in M1 or M2 |
| `03_audit_and_zone3_diagnostics.ipynb` | stored forecasts, hourly data, `reports/phase3a/tables/` | NumPy, pandas, SciPy, matplotlib, seaborn and a Jupyter kernel; **no** PyTorch, Chronos-2 or LightGBM | **re-executed from a clean kernel in M2** (15 code cells, 0 errors); details in [`reports/m2_notebook03_check.md`](reports/m2_notebook03_check.md) |

Smallest environment verified for notebook 03, and the command (run from the repository root; it **overwrites** the tracked `reports/figures/3a_*.png`, so use a scratch clone if you only want to check):

```bash
python -m pip install -e . matplotlib seaborn ipykernel nbclient nbformat nbconvert
python -m nbconvert --to notebook --execute --inplace notebooks/03_audit_and_zone3_diagnostics.ipynb
```

Use `python -m nbconvert`, **not** `python -m jupyter nbconvert`: in the check the latter dispatched to the `jupyter-nbconvert` found on `PATH` (the system Python's) and ran the notebook outside the virtual environment.

The committed outputs of notebook 03 were produced with matplotlib 3.9.2, NumPy 2.5.4, pandas 2.3.3 and SciPy 1.18.1. Re-running the command above with matplotlib 3.9.2 reproduces them exactly (identical tables and numbers, pixel-identical figures).
With matplotlib 3.11.2 (also run) all tables and numbers are identical, but figures differ slightly in layout and size, and a harmless `findfont ... semibold` message appears in the outputs of cells 5 and 13.

## Dataset and provenance

**Power Consumption of Tetouan City**, UCI Machine Learning Repository dataset 849, DOI [10.24432/C5B034](https://doi.org/10.24432/C5B034).
52,416 rows every 10 minutes from 2017-01-01 00:00 to 2017-12-30 23:50 (31 Dec is absent): three zone power series plus temperature, humidity, wind speed and two
"diffuse flow" variables. File SHA-256 `ca8b2f30...ae3a40`, download date and what the source does not state: [`data/raw/SOURCE.md`](data/raw/SOURCE.md).
Citation: Salam, A. & El Hibaoui, A. (2018). *Comparison of Machine Learning Algorithms for the Power Consumption Prediction - Case Study of Tetouan City.* IRSEC 2018, IEEE.
Check the UCI page for the dataset's terms of use.

Phase 1 findings (full detail in [`reports/data_quality_report.md`](reports/data_quality_report.md), [`reports/forecasting_problem_definition.md`](reports/forecasting_problem_definition.md) and notebook 01):
complete 364 x 144 grid with no missing values or duplicates; daily seasonality dominates; the daily maximum falls at 18:00-21:00 on more than 97 % of days in every zone;
wind speed is a two-state artefact; 16 isolated load spikes/dips are flagged, not altered; temperature has one +6.9 deg C step at 2017-12-01 00:00.
The hourly dataset (`data/processed/tetouan_hourly.csv`, 8,736 rows) holds the **mean** of six 10-minute readings (never a sum); aggregation is verified by `verify_hourly_aggregation`.

## Results

Protocol: a forecast is issued every day at 00:00 and covers 48 hourly steps, for each of three zones. Models are refitted weekly on expanding data with purging
(training targets strictly before the refit time). Blocks: warm-up 1 Jun-30 Aug, **validation 1 Sep-30 Oct** (all tuning and selection), **test 1 Nov-29 Dec (59 issue days)**.
Metric: WAPE = sum|error| / sum|actual|. Every figure below was recomputed from the stored forecast files (`data/processed/forecasts/*.csv.gz`) during this change and matches the reports.

### Point accuracy, test block (WAPE %, mean of the three zones)

| Model | Zone 1 | Zone 2 | Zone 3 | Mean of zones |
|---|---|---|---|---|
| Seasonal naive (mean of 7 days, selected baseline) | 3.10 | 4.71 | 7.42 | 5.08 |
| LightGBM (`S0`: calendar + load history) | 2.21 | 2.80 | 7.59 | 4.20 |
| Chronos-2 zero-shot, `C1` (+ known-future calendar covariates), 8,192 h context | 2.11 | 2.55 | 5.63 | 3.43 |

Source: [`reports/phase2/test_metrics_by_zone.csv`](reports/phase2/test_metrics_by_zone.csv) (with 95 % day-block bootstrap intervals), [`reports/phase2/test_mean_wape.csv`](reports/phase2/test_mean_wape.csv),
[`reports/phase2/test_paired_comparisons.csv`](reports/phase2/test_paired_comparisons.csv).

**Secondary view (M4): the same statistic on every block.** Not a new holdout; validation was used for tuning and selection, and the warm-up forecasts of the tuned models
use settings chosen on validation (see [`reports/m4_holdout_reporting.md`](reports/m4_holdout_reporting.md)).

| Model (mean-of-zones WAPE %) | Warm-up (91 days) | Validation (60 days) | **Test (59 days)** |
|---|---|---|---|
| Chronos-2 `C1` | 3.30 | 3.88 | **3.43** |
| LightGBM `S0` | 4.17 | 4.16 | **4.20** |
| Seasonal naive (mean of 7 days) | 5.42 | 5.37 | **5.08** |

The ordering is the same in all three blocks ([`reports/m4/`](reports/m4/); `tests/test_reporting.py` checks that the test and validation columns equal the frozen files).

* LightGBM is **not** better than the baseline in Zone 3 (paired interval -0.74 to +1.06 pp); Zone 3's irregular mid-November level is the main cause (largest daily errors on 19-21 Nov).
* **Dependence-aware re-check (Phase 3A).** Consecutive 48-hour forecasts overlap, so the Phase 2 day-bootstrap is optimistic. Under block bootstraps and Diebold-Mariano tests
  ([`audit_model_comparison.csv`](reports/phase3a/tables/audit_model_comparison.csv)), Chronos-2 minus LightGBM on the mean of zones is -0.77 pp and its interval excludes 0 under all 8 methods tried;
  per zone the sign is the same but significance is fragile in Zones 1 and 2 (e.g. Zone 1 Diebold-Mariano p = 0.054 with lag 1; Zone 2 intervals include 0 with 3- and 7-day blocks) and in Zone 3 under lag 7 (p = 0.071).
  Read the Chronos-2 advantage as real on average and small in Zones 1-2.
* Weather adds nothing deployable: LightGBM `S1` (observed weather up to issue time) is no better than `S0` on validation (4.27 vs 4.16 %, `selection.json`); the oracle `S2` helps only Zone 3 ([`phase2_results.md`](reports/phase2_results.md)).

### Prediction intervals, test block (pooled over zones)

| Method | 80 % coverage | 80 % width (% of load) | 95 % coverage | 95 % width |
|---|---|---|---|---|
| Chronos-2 native quantiles | 82.4 | 9.8 | 97.8 | 23.2 |
| Chronos-2 + rolling conformal | 81.6 | 9.8 | 94.8 | 20.9 |
| LightGBM + rolling conformal | 81.9 | 12.1 | 94.1 | 23.6 |
| LightGBM quantile regression | 81.5 | 14.6 | 94.1 | 29.9 |
| Seasonal naive + rolling conformal | 79.8 | 16.0 | 94.1 | 29.3 |

Source: [`reports/phase2/interval_metrics.csv`](reports/phase2/interval_metrics.csv). On validation the conformal intervals under-cover (about 75-77 % at the 80 % level) because the calibration window came from another season; they adapt by the test block.
Coverage with dependence-aware (7-day block) bootstrap intervals per zone: [`audit_interval_coverage.csv`](reports/phase3a/tables/audit_interval_coverage.csv).

### Peaks, test block

Daily-peak magnitude error (MAPE %) for Chronos-2 / LightGBM / selected baseline: Zone 1 1.9 / 2.2 / 2.8, Zone 2 2.0 / 2.7 / 4.1, Zone 3 4.0 / 4.9 / 4.7; the peak hour is exact on 90 % / 84 % / 41 % of days for
Chronos-2 in Zones 1 / 2 / 3 ([`reports/phase2/peak_metrics.csv`](reports/phase2/peak_metrics.csv)).
Alert policies (pre-registered in [`reports/phase3a/peak_policy_preregistration.md`](reports/phase3a/peak_policy_preregistration.md), thresholds computed only from data before the issue time):
the Phase 2 annual-percentile threshold is a seasonal flag (no hour above it in Nov-Dec for Zones 1 and 3), which motivated 28-day rolling thresholds. With the primary peak-day policy no model flags any of the 27 actual peak days of Zone 1 on the test block
([`peak_day_events.csv`](reports/phase3a/tables/peak_day_events.csv)); scores are shown as "n/a", never 0, when nothing was predicted or too few events exist. Everything here is descriptive, not a validated alert system.

### Audit of the evaluation (Phase 3A)

All eight structural checks of the stored forecasts pass ([`audit_structural.csv`](reports/phase3a/tables/audit_structural.csv): unique keys, steps 1-48, issue at 00:00, `target = issue + (step-1) h`, `y_true` equals the hourly data in all 332,640 rows, no NaN).
Feature rows are unchanged when all data after the issue time is removed (`audit_feature_truncation.csv`: 0 changed rows in 17,136 checked); Chronos-2 contexts end at issue time minus 1 h and its future covariates are calendar-only (`audit_chronos_inputs.csv`);
conformal intervals are identical when later outcomes are masked (`audit_conformal_masking.csv`). Notebook 03 reports the same audit together with the Zone 3 diagnostics.

## Explainability (M7)

Measured on the validation block with one LightGBM `S0` model per zone fitted on 1 Sep 2017 ([`reports/m7_explainability.md`](reports/m7_explainability.md)):
shuffling the **same-hour lags** (load at the same clock hour 1-7 days earlier) adds 14-16 points of WAPE, and they carry 70-79 % of the TreeSHAP attribution.
Hour/day-of-week (0.2-2.4 pp) and sunset time (0.7-0.8 pp) follow; holidays matter a little in Zones 1-2; Ramadan is 0 because validation has no Ramadan day.
LightGBM is therefore mostly a learned, calendar-aware correction of the seasonal-naive forecast. Importance is not causality, correlated families share credit, and
**there is no comparable explanation for Chronos-2** (only the C0/C1/C2 covariate ablation). `python scripts/run_explainability.py` regenerates `reports/m7/` in about 20 s.

## Dashboard (eight pages)

`streamlit run app/streamlit_app.py` - every replay page carries a banner stating that it is a 2017 backtest replay with assumed units; the *Beyond the Data* page carries a different, "not evaluated" banner. Screenshots: [`reports/screenshots/`](reports/screenshots/).

| Page | Content |
|---|---|
| Overview | Historical load of the three zones and what the data cover; daily rhythm and calendar structure; descriptive statistics |
| Forecast Explorer | Pick backtest block (warm-up / validation / test), zone and issue date; 48-hour forecasts of the primary models vs. the observed outcome, 80/95 % bands, optional rolling alert threshold, per-day error table; CSV download |
| Peak Analytics | Four tabs: rolling thresholds, peak magnitude and timing, high-load event detection, uncertainty-aware alert levels |
| Model Evaluation | Accuracy per zone and period, error by forecast step, dependence-aware Chronos-2 vs LightGBM comparison, interval calibration |
| Zone Diagnostics | Where the error is, the 19-21 Nov episode, error by demand regime and by weather at the target hour, why the peak hour is hard to hit |
| Explainability (M7) | Grouped permutation importance and TreeSHAP shares by feature family and forecast step for LightGBM; explicit note that Chronos-2 is not explained |
| Beyond the Data (M8) | The one forecast issued at 2017-12-31 00:00 for 31 Dec 2017 - 1 Jan 2018, hours with **no observations**: three models, Chronos-2 native band, daily summary with "observed = n/a". Own purple "Not evaluated" banner; this forecast never appears on the replay pages ([`reports/m8_beyond_data_forecast.md`](reports/m8_beyond_data_forecast.md)) |
| Methodology & Limitations | Data, chronological backtest, frozen model selection, audit results, statistical comparison, limitations |

The app reads only tracked files (`data/processed/`, `reports/phase2/selection.json`, `reports/phase3a/tables/`, `reports/m4/`, `reports/m7/`, `reports/m8/`); it needs no GPU, weights or network, and never runs a model:
the M8 forecast is precomputed by `scripts/make_beyond_data_forecast.py`.

## Architecture and repository layout

Diagram and design notes: [`docs/architecture.md`](docs/architecture.md).

```text
data/raw/          original UCI files (git-ignored except SOURCE.md; never modified)
data/interim/      10-minute standardised data + anomaly flags (git-ignored, regenerated by notebook 01)
data/processed/    tetouan_hourly.csv and forecasts/*.csv.gz (all stored backtest forecasts; tracked, SHA-256 frozen)
src/moroccan_energy/
  data_loader.py       download, checksum verification, typed loading
  data_validation.py   schema, gap/duplicate checks, clock-change tests, outlier flags
  preprocessing.py     hourly aggregation + verification, rolling-origin schedule
  config.py            single source for backtest periods, horizon, zones and project paths (M5)
  calendar_features.py Moroccan holidays and Ramadan (31 Dec 2016 - 31 Jan 2018) with a coverage guard, calendar covariates
  features.py          leakage-safe (issue time, step) feature table
  models.py            seasonal-naive baselines, direct multi-horizon LightGBM
  chronos_model.py     zero-shot Chronos-2 with known-future / past-only covariates (heavy deps, lazy import)
  backtest.py          weekly-refit rolling-origin backtest with purging
  metrics.py           WAPE/MAE/RMSE, peak errors, interval scores, day-block bootstrap
  intervals.py         rolling split-conformal prediction intervals
  audit.py             structural / chronological audits, dependence-aware bootstraps, Diebold-Mariano
  reproduction.py      comparison of recomputed vs stored forecasts, frozen-artefact re-hashing (used by scripts/check_reproduction.py)
  reporting.py         read-only WAPE summaries over the warm-up, validation and test blocks (M4)
  forecast.py          forecast() for new input: validation, gap policy, frozen models, CLI (M6)
  explain.py           feature families, grouped permutation importance, TreeSHAP and gain by family (M7)
  diagnostics.py       level-vs-shape error split, issue context, weather bins, zone transfer
  peak_decision.py     causal rolling thresholds, event metrics, alert levels
  app_data.py, viz.py  data access and Plotly figures for the dashboard (no Streamlit import in app_data)
  peak_analysis.py, plotting.py   Phase 1 helpers (plotting.py imports matplotlib: install the `notebooks` extra to use it)
app/               Streamlit entry point (streamlit_app.py), shared UI helpers (ui.py), one module per page in views/
scripts/           run_phase2.py, run_phase3a.py, check_reproduction.py, freeze_phase2_artifacts.py, capture_screenshots.py,
                   report_all_blocks.py (M4), run_explainability.py (M7), make_beyond_data_forecast.py (M8), check_notebooks.py (M9), audit_smart_meter.py (M10)
tests/             pytest suite (198 tests)
docs/              architecture.md (data-flow diagram, time-discipline rules, environments)
.github/workflows/ ci.yml (tests, notebooks, Docker image); Dockerfile, .dockerignore at the root
data/external/     smart_meter_morocco/SOURCE.md (raw CSVs git-ignored; M10)
notebooks/         01 data understanding, 02 backtest results, 03 audit and Zone 3 diagnostics
reports/           phase2/ (selection, tuned parameters, metric tables, run log), phase3a/ (frozen hashes, pre-registration, tables),
                   figures/, screenshots/, reproduction/ (JSON results of the reproduction check), reproduction_check.md,
                   installation_check.md, m2_notebook03_check.md, data_quality_report.md, forecasting_problem_definition.md, phase2_results.md,
                   m4/ + m4_holdout_reporting.md, m7/ + m7_explainability.md, m8/ + m8_beyond_data_forecast.md, m10/ + m10_smart_meter_audit.md, final_check.md
pyproject.toml, requirements.txt, requirements-research.txt, requirements-tested-clean-env.txt
LICENSE (MIT, original code only), THIRD_PARTY_NOTICES.md
```

Data flow: raw CSV -> `data_loader` -> `preprocessing` (hourly, verified) -> `features` -> `backtest` (baselines, LightGBM, Chronos-2) -> `data/processed/forecasts/*.csv.gz` -> `intervals`, `metrics`, `audit`, `diagnostics`, `peak_decision`
-> `reports/` tables -> `app_data` -> Streamlit pages. The dashboard sits at the end of this chain and never calls the models.

## Reproducibility and quality controls

* Raw file pinned by SHA-256; loading fails on any mismatch. No absolute paths in the code.
* **198 tests** (listed by `pytest --collect-only`) cover loading, validation, hourly aggregation, calendar features and the coverage guard, feature leakage (truncation tests, same-hour lag rule), backtest purging,
  an end-to-end test that replaces all data after the issue time by garbage and verifies unchanged forecasts, metric formulas, conformal validity, audit utilities, peak-alert logic, and the dashboard
  (every page renders, historical labelling is present, unavailable scores show "n/a", the not-evaluated forecast stays on its own page), plus the M4-M10 additions: all-blocks report against the frozen headline,
  `forecast()` validation and parity, explainability methods, and the smart-meter audit helpers.
* **Frozen artefacts.** `reports/phase3a/frozen_artifacts.json` holds the SHA-256 of 19 Phase 2 files (forecasts, selection, tuned parameters, metric tables); `tests/test_diagnostics_frozen.py` fails if any changes.
  `.gitattributes` stops git from rewriting their bytes (for example CRLF conversion on Windows).
* **Reproduction spot check (M3).** All 90,720 stored baseline forecasts, the first weekly LightGBM refit of validation and test in every zone, and all Chronos-2 validation and test forecasts (point and quantiles) were recomputed and compared with the stored files:
  no group differs; the largest relative difference is 2.2e-16 (one unit in the last place, CSV round-trip noise), and the Chronos-2 forecasts are bit-identical on the original machine. LightGBM also reproduces after upgrading to LightGBM 4.7.0 / NumPy 2.5.4.
  Coverage limits (6 of 93 LightGBM refits, no warm-up block, no intervals, no re-tuning, one GPU) are stated in [`reports/reproduction_check.md`](reports/reproduction_check.md); raw results in `reports/reproduction/*.json`.
* **One source for the protocol (M5).** Periods, horizon, zones and paths live in `src/moroccan_energy/config.py`; `tests/test_config.py` pins them to the frozen Phase 2 values and to the issue days in the
  stored forecasts, and fails if a literal block boundary reappears in `src/`, `scripts/` or `app/`. After the refactor, `scripts/check_reproduction.py --stage baselines lgbm` reproduced all 33 groups and
  `scripts/run_phase3a.py` regenerated every Phase 3A table byte-identically.
* Nothing is imputed, simulated or silently dropped; anomalies are flagged, never altered.

## Second dataset: Moroccan smart meters (M10, audit only)

The public *High-Resolution Load Dataset from Smart Meters Across Various Cities in Morocco* (Bensalah, Zenodo 16423697, CC BY 4.0) was downloaded (MD5 checksums match Zenodo) and audited; **nothing was modelled**.
Full report: [`reports/m10_smart_meter_audit.md`](reports/m10_smart_meter_audit.md). Main findings:

* **Clock.** The three 10-minute files (Laayoune, Boujdour, Foum Eloued; Sep 2022 - May 2024) fall back one hour on the EU dates (30 Oct 2022, 29 Oct 2023) and spring forward at the end of Ramadan,
  with no change at the start of Ramadan. That is neither UTC nor Morocco's civil time (checked against tzdata), but matches Morocco's pre-2018 summer-time rule. Across the October 2022 change the daily load
  profile moves exactly 60 min earlier on the file clock in all three cities (control dates: 0-20 min), so behaviour stayed on civil time while the file clock changed.
* **Marrakech** (30 min, kW): every midnight row carries the previous day's date (365 rows), plus off-grid, repeated and out-of-order stamps; CR-only line endings.
* **Outages written as 0:** blocks of 13.7 h, 16.2 h and 42.8 h in which every zone of two or three cities is exactly 0 at the same time; long flatlines and large spikes.
* **Not comparable with Tetouan:** amperes (no voltage or power factor given) in three cities, different years and climates, no weather. A follow-up study would need the clock and outage conventions confirmed by the authors and its own protocol.

## Known issues and open work

* **Before publishing:** notebook 01 contains three saved log lines with absolute local paths that include the author's Windows user-directory name; notebook 03's title still reads "Phase 3A (1/2)" although no second notebook exists. Neither was changed (notebook outputs are kept byte-for-byte).
* **CI has not run on GitHub** (no remote yet). Its three jobs were reproduced locally (see [`reports/final_check.md`](reports/final_check.md)), but not on Linux runners or Python 3.11.
* **Not a service:** no saved model (LightGBM is refitted on each `forecast()` call, about 6 s), no scheduler, no monitoring, no weather-forecast input.
* **Evidence limits:** one year of Tetouan data, one 59-day used holdout, units and clock assumed; Chronos-2's pretraining data were not checked for this series; explainability covers LightGBM only.
* **Smart-meter data:** audited only; clock and outage conventions need the authors' confirmation before any modelling.
* Under NumPy 2.5 with pandas 2.3.3 the test run emits many `DeprecationWarning`s ("generic unit for NumPy timedelta") raised inside pandas; they do not fail any test.

## Verification of this installation

See [`reports/installation_check.md`](reports/installation_check.md) for the exact commands, environment and results of the clean-environment check.
