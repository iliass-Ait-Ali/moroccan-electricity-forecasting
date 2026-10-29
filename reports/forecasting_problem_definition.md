# Forecasting problem definition (Phase 1 output)

*Derived from `notebooks/01_data_understanding_eda.ipynb` §12. No model has been trained. All dates were checked against the
actual timestamps of the downloaded data (first hour 2017-01-01 00:00, last hour 2017-12-30 23:00; 8,736 hourly values).*

## 1. Targets

| Target | Definition | Unit |
|---|---|---|
| `zone_1`, `zone_2`, `zone_3` | mean of the six 10-minute power readings inside the hour (hour label = hour start) | kW (assumed — the source states no unit) |
| daily peak, hour of daily peak | maximum hourly value of a calendar day and its hour | secondary targets for peak metrics |

Each zone is modelled separately first (the zones differ in size, weekly pattern and seasonal shape).

## 2. Horizons and issue time

* Forecasts are **issued at 00:00** each day (step 24 h) and cover **24 h** (steps 1–24) and **48 h** (steps 1–48).
* The hourly bin labelled `H` is complete at `H+1h`; the latest usable observation at issue time `t` is bin `t − 1h`.
* Results are reported per step and in buckets 1–6 h, 7–24 h, 25–48 h.

## 3. Known-future vs unknown-future inputs

| Input | Available at issue time? | Use |
|---|---|---|
| hour, day of week, month, day of year, weekend, public holiday, Ramadan day, sunset time | yes (deterministic or officially announced) | allowed |
| past load (lag *L* for step *h* only if **L ≥ h**) and rolling statistics ending at `t − 1h` | up to `t − 1h` | allowed |
| observed weather at the target hour | **no** | forbidden as a plain feature |
| weather observed up to `t − 1h` | yes | scenario **S1** |
| weather forecasts for the target hour | yes in production, **absent from this dataset** | not testable in Phase 2 |
| observed weather at the target hour as an *oracle* | no | scenario **S2**, reported separately as an upper bound, never as a deployable result |

Scenario **S0** = calendar + load history only.

## 4. Chronological split

| Block | Start | End | Days | Hours | Share |
|---|---|---|---|---|---|
| train | 2017-01-01 00:00 | 2017-08-31 23:00 | 243 | 5,832 | 66.8 % |
| validation | 2017-09-01 00:00 | 2017-10-31 23:00 | 61 | 1,464 | 16.8 % |
| test | 2017-11-01 00:00 | 2017-12-30 23:00 | 60 | 1,440 | 16.5 % |

Checked in the notebook: contiguous, non-overlapping, every hour used once.

* Ramadan (27 May–25 Jun, 30 days) and every Eid except Mawlid (1–2 Dec) lie in **train**: they can be learned but not validated.
* Regimes differ between blocks (mean temperature 19.1 / 21.5 / 15.1 °C; Zone 3 mean load 20,230 / 14,080 / 11,954 kW).
* Model selection uses validation origins only; the test block is touched once.

## 5. Rolling-origin evaluation

* Issue times every 24 h at 00:00; expanding training window; 48-h target windows must lie fully inside the evaluation block.
* **Validation:** 60 issue times, 2017-09-01 → 2017-10-30. **Test:** 59 issue times, 2017-11-01 → 2017-12-29.
* **Purging:** training pairs whose target hour falls in the evaluation block are removed, i.e. the last training issue time is
  2017-08-30 00:00 (before validation) and 2017-10-30 00:00 (before test).
* Weekly refit inside the backtest (to be compared with daily refit).
* Uncertainty of every metric: block bootstrap over days.

## 6. Leakage rules

1. A feature for target hour *T* may use only data with timestamps ≤ `t − 1h`.
2. For step *h*, lag *L* is allowed only if *L ≥ h* (24-h lag: steps 1–24; 48-h and 168-h lags: all 48 steps).
3. Rolling statistics: `y.shift(1).rolling(w)` on a series indexed by issue time, never aligned on the target.
4. Thresholds (e.g. peak P95), scalers and encoders are fitted on the training period only.
5. Every feature must pass the **truncation test**: build it with the full series and with the series cut at `t − 1h`; values must be identical.
6. No shuffling before splitting.

## 7. Metrics

MAE, RMSE, WAPE (Σ|y−ŷ| / Σ|y|), MASE against seasonal naive, **peak-demand error** (daily peak magnitude error, peak-hour error,
hit rate of training-defined P95 hours), **prediction-interval coverage** (80 % and 95 %, with mean width and pinball loss).
Breakdown by zone, step bucket, weekday/weekend/holiday, season and block.

## 8. Baselines

Seasonal naive with period 24 h (steps ≤ 24; 48 h beyond) and 168 h.

## 9. Limitations that shape the design

* One calendar year: annual seasonality cannot be separated from 2017 events; Ramadan and each Eid occur once.
* Zone 3 is non-stationary (trend strength 0.985; level 20k → 14k → 12k kW across blocks); zone shares shift abruptly (25–26 Oct).
* Weather is mostly a proxy for season in this data (calendar-adjusted correlations |ρ| ≤ 0.13), and wind speed is a two-state artefact.
* Units, time-zone convention and the meaning of the solar variables are assumptions (see the data-quality report).
