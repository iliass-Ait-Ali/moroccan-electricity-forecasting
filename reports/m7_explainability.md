# M7 - what the LightGBM model relies on (2026-11-24)

*Written for: a reviewer or interviewer asking "what drives your model's forecasts, and how do you know?"*

## Method

* **Model:** `lgbm_S0` with the frozen validation-tuned parameters (`reports/phase2/best_lgbm_params.json`). One model per zone, fitted once at **2017-09-01** on every row whose target lies before that instant (134,232 rows), then used for all 60 **validation** issue days (2,880 rows per zone). The test block is not used. The backtest refits weekly; this single fit scores 3.38 / 4.62 / 4.74 % WAPE against 3.33 / 4.50 / 4.66 % for the weekly-refit forecasts, so it is a faithful stand-in.
* **Feature families** (`src/moroccan_energy/explain.py`, every model column in exactly one family, checked by a test): recent load level (last 24 h), same-hour lags (1-7 days back), hour of day / day of week, sunset / daylight, public holidays, Ramadan, forecast step.
* **Grouped permutation importance:** all columns of a family are shuffled with one row permutation (so within-family correlation is kept), and the increase in WAPE is measured; 10 shuffles, seed 0.
* **TreeSHAP:** exact per-row contributions from LightGBM (`pred_contrib=True`, no extra dependency), summed within each family, averaged as absolute values, split by forecast-step bucket. Units: the model's relative target (load divided by the mean of the last 168 h).
* **Split gain:** LightGBM's built-in importance, summed by family, for comparison only.

Commands: `python scripts/run_explainability.py` (about 20 s; writes only `reports/m7/`). Tests: `tests/test_explain.py` (family coverage, zero importance for a constant family, seed reproducibility, SHAP additivity to the prediction, shares sum to 100 %).

## Results

Permutation importance, WAPE increase in percentage points (mean of 10 shuffles; standard deviations 0.00-0.26):

| Family | Zone 1 | Zone 2 | Zone 3 |
|---|---|---|---|
| Same-hour lags (1-7 days back) | 14.66 | 13.73 | 16.24 |
| Hour of day / day of week | 1.05 | 2.38 | 0.24 |
| Sunset / daylight | 0.69 | 0.72 | 0.77 |
| Public holidays | 0.13 | 0.45 | -0.01 |
| Recent load level (last 24 h) | 0.12 | 0.24 | 0.39 |
| Forecast step | 0.00 | 0.00 | -0.01 |
| Ramadan | 0.00 | 0.00 | 0.00 |

TreeSHAP share of the total attribution (all steps), %: same-hour lags 78.8 / 69.5 / 75.8; hour/day-of-week 9.8 / 14.9 / 4.4; sunset 7.4 / 8.3 / 9.9; recent level 2.0 / 3.8 / 8.5; holidays 1.5 / 2.9 / 0.7; Ramadan 0.4 / 0.5 / 0.4; forecast step 0.1 / 0.2 / 0.2 (Zones 1 / 2 / 3). Split gain gives the same ranking with an even larger share for the lags (82-89 %).

Full tables: [`m7/lgbm_permutation_importance.csv`](m7/lgbm_permutation_importance.csv), [`m7/lgbm_shap_by_family.csv`](m7/lgbm_shap_by_family.csv) (including steps 1-6 / 7-24 / 25-48), [`m7/lgbm_gain_by_family.csv`](m7/lgbm_gain_by_family.csv), [`m7/run_info.json`](m7/run_info.json). Dashboard page: *Explainability*.

## Interpretation

* **The model is mostly a learned, calendar-aware seasonal-naive forecast.** The same-hour lags carry about three quarters of the attribution, and shuffling them adds 14-16 points of WAPE. This is consistent with Phase 2, where LightGBM improves on the seasonal-naive baseline by about 1 point: it learns how to weight and correct the lags, not a different signal.
* **Calendar shape is second.** Hour/day-of-week matters most in Zone 2 and least in Zone 3. Sunset time matters similarly in all zones: it moves the evening peak through the season.
* **Zone 3 leans more on the recent level** (8.5 % of SHAP vs 2-4 % elsewhere; 11 % for steps 1-6). This is suggestive only: on the test block Phase 3A found level error to be a larger share of LightGBM's squared error in Zone 3 (63 %) than in Zones 1-2 (33-41 %, `diag_level_shape_summary.csv`), but on validation the pattern does not hold (46 % vs 54-60 %).
* **Near steps use more recent information.** In Zone 3 the recent-level and sunset families gain weight for steps 1-6, and in Zone 2 the same-hour lags do; in Zones 1-2 hour/day-of-week gains weight for steps 7-48.
* **Holidays:** small but non-zero in Zones 1-2. Validation contains Eid al-Adha (1-2 Sep) and 1 Muharram (22 Sep).

## Caveats (what this does not show)

* **Not causal.** Importance describes what this fitted model uses, not what drives demand.
* **Correlated families share credit.** Recent level and same-hour lags both carry the current load level; a small number means *replaceable given the other families*, not *useless*.
* **Ramadan = 0 is a property of the evaluation window**: no validation day is in Ramadan. SHAP still gives it a small constant share because SHAP measures deviations from the training average, which includes Ramadan days. The Phase 2 ablation (`lgbm_S0_noRamadan`, mean validation WAPE 4.18 % vs 4.16 %) is the relevant evidence.
* **Weather is not in the selected model** (S0). The S1/S2 comparison in Phase 2 is the evidence on weather.
* **No Chronos-2 explanation.** Chronos-2 is a pretrained transformer used zero-shot. The only input evidence is the covariate ablation (C0 4.05 %, C1 3.88 %, C2 3.91 % mean validation WAPE). Attention weights or perturbation analyses were not attempted.
* **One validation window of 60 days, one fit per zone.** The ranking is very clear (the top family is 6-21 times larger than the next), but the smaller values are window-specific.
