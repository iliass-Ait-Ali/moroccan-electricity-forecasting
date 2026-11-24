# M8 - one forecast beyond the end of the data (NOT evaluated) (2026-11-24)

*Written for: a reviewer who wants to see the models used the way a forecaster would use them, on hours that have not happened in the data, and who needs to know exactly what such a forecast does and does not show.*

## What was produced

* **Issue time:** 2017-12-31 00:00 (file clock). The dataset's last observation is 2017-12-30 23:00; 31 Dec 2017 is absent from the UCI file.
* **Targets:** 31 Dec 2017 00:00 - 1 Jan 2018 23:00 (48 hours). **No observation exists for any of them, so nothing here is evaluated.**
* **Models:** the three frozen Phase 2 models through the validated `forecast()` function of M6: seasonal naive (mean of 7 days), LightGBM `S0` (refitted on every row with a target before the issue time, frozen parameters), Chronos-2 `C1` with an 8,192-hour context and its native 2.5 / 10 / 50 / 90 / 97.5 % quantiles. Nothing was tuned or selected.
* **Calendar:** 31 Dec 2017 is a Sunday; 1 Jan 2018 is a Monday and a public holiday. M5 added January 2018 (two fixed holidays, no moveable date) to the verified calendar, so the holiday features of these targets are known, not assumed absent.
* **Files:** [`m8/beyond_data_forecast.csv`](m8/beyond_data_forecast.csv) (432 rows = 3 zones x 3 models x 48 h) and [`m8/run_info.json`](m8/run_info.json) (input-validation report per zone and model, library versions, generation time). Command: `python scripts/make_beyond_data_forecast.py` (heavy environment and cached weights for Chronos-2; `--skip-chronos` for the other two).
* **Dashboard:** page *Beyond the Data*, with its own purple "Not evaluated - forecast beyond the end of the data" banner instead of the replay banner. The replay pages never load this file (`AppData.beyond` is separate from `AppData.forecasts`), and the tests check that the replay data stop at the 29 Dec issue and that no replay page shows the M8 banner.

## Numbers (daily mean / peak forecast, assumed kW)

| Zone | Model | Sun 31 Dec mean | Mon 1 Jan mean | Mon 1 Jan peak (hour) |
|---|---|---|---|---|
| Zone 1 | Chronos-2 | 27,105 | 29,020 | 39,539 (18:00) |
| Zone 1 | LightGBM | 27,118 | 28,420 | 38,860 (18:00) |
| Zone 1 | Seasonal naive | 29,293 | 29,293 | 40,027 (18:00) |
| Zone 2 | Chronos-2 | 22,114 | 24,082 | 33,406 (18:00) |
| Zone 2 | LightGBM | 22,087 | 23,279 | 32,393 (18:00) |
| Zone 2 | Seasonal naive | 24,190 | 24,190 | 33,055 (19:00) |
| Zone 3 | Chronos-2 | 11,712 | 11,682 | 16,803 (20:00) |
| Zone 3 | LightGBM | 11,525 | 11,433 | 16,159 (19:00) |
| Zone 3 | Seasonal naive | 11,306 | 11,306 | 16,543 (20:00) |

The seasonal-naive forecast is identical on both days by construction: for both 24-hour halves it averages the same clock hour over the 7 latest observed days.

## How to read it

* **Plausibility, not accuracy.** In Zones 1 and 2 the two learned models forecast a Sunday about 7-9 % below the seasonal-naive average of the last week and a partial recovery on the Monday holiday; in Zone 3 all three models are within about 4 % of each other on both days. Every model keeps the daily peak in the evening (18:00-20:00). That is all that can be said. Whether New Year's Day 2018 really looked like this is unknown.
* **Holiday knowledge is thin.** LightGBM's training targets never include 1 Jan 2017 (the first 9 days cannot be targets because the lag features need history), so its holiday effect is learned from the 15 other 2017 holiday days (mixed seasons, none of them a New Year's Day).
* **The Chronos-2 band is model-based.** On the test block its native 80 % / 95 % intervals covered 82.4 % / 97.8 %, but that calibration is not evidence about these two particular days.
* **Still not 2026 and not production.** It is one date just after the data, made with the same pipeline as the backtest, on the same clock and in the same (assumed) unit. There is no saved model, no scheduler and no weather-forecast input.

## Reproducibility

`tests/test_forecast_validation.py::test_stored_beyond_data_forecast_is_reproduced` recomputes the stored seasonal-naive and LightGBM rows for Zone 2 and requires agreement to 1e-6 relative (the CSV stores 6 decimals). The Chronos-2 rows were generated once on the original machine (RTX 4060, PyTorch 2.6.0+cu118, chronos-forecasting 2.3.2). M6 showed that a single-item Chronos-2 call reproduces the stored backtest to about 1e-6 relative on that machine.
