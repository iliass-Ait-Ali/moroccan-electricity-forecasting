# M3 - reproduction spot check of the stored forecasts (2026-11-03)

*Written for: a reviewer who wants to know whether the stored Phase 2 forecasts in `data/processed/forecasts/` are what the code in this repository produces, and how far that was checked.*

## Question and method

Can the code recompute the stored forecasts from `data/processed/tetouan_hourly.csv`? `scripts/check_reproduction.py` recomputes a subset with the **same configuration as the original pipeline** (it imports `run_phase2.py` for periods, blocks, the tuned LightGBM parameters and the selection), joins the result with the stored file on (zone, model, issue time, step) and reports differences. It is **read-only**: it never calls the pipeline's `save`, writes nothing under `data/processed/forecasts/` or `reports/phase2/`, refuses to write its summary there, loads Chronos-2 with `HF_HUB_OFFLINE=1` (cached weights only) and re-hashes the 19 frozen artefacts before and after each run.

**Tolerances, fixed before the first run** (relative to the stored value): seasonal-naive baselines 1e-12, LightGBM 1e-6, Chronos-2 1e-3. Verdicts: `IDENTICAL` (every value equal), `WITHIN TOLERANCE`, `DIFFERS`.

## What was recomputed

| Stage | Recomputed | Stored rows of that model | Coverage |
|---|---|---|---|
| Baselines (`snaive_24`, `snaive_168`, `snaive_mean7`) | every period, zone and issue day | 90,720 | 100 % |
| LightGBM `lgbm_S0` (the selected variant) | **the first weekly refit block** of validation (refit 2017-09-01) and of test (refit 2017-11-01), per zone: 6 model fits, 7 issue days each | 30,240 (all periods) | 2,016 rows = 6.7 % (6 of 93 refits) |
| Chronos-2 `chronos2_C1_ctx8192` (the selected variant) | **all** validation and test issue days, per zone, one call per zone exactly as in the original run | 30,240 (all periods) | 17,136 rows = 56.7 % (the whole test block, no warm-up) |

## Results

| Environment | Baselines | LightGBM `S0` | Chronos-2 `C1` |
|---|---|---|---|
| **Original** (`.venv`: Python 3.13.0, NumPy 2.0.2, pandas 2.2.3, LightGBM 4.5.0, PyTorch 2.6.0+cu118, chronos-forecasting 2.3.2, NVIDIA RTX 4060 Laptop GPU) - [`reproduction/original_env_gpu.json`](reproduction/original_env_gpu.json) | 27 / 27 groups reproduced; worst relative difference 2.2e-16 | 6 / 6; worst 2.1e-16; WAPE difference <= 1.8e-15 pp | 6 / 6; **worst relative difference 0 for the point forecast and for the 0.025 / 0.5 / 0.975 quantiles**; WAPE difference 0 |
| **Clean** (fresh venv from `requirements.txt`: NumPy 2.5.4, pandas 2.3.3, **LightGBM 4.7.0**, scikit-learn 1.9.1; CPU; no PyTorch) - [`reproduction/clean_env_cpu.json`](reproduction/clean_env_cpu.json) | 27 / 27; worst 2.2e-16 | 6 / 6; worst 2.1e-16 | not run (needs the heavy environment) |

No group `DIFFERS` (original environment: 9 identical + 30 within tolerance; clean environment: 6 + 27). The frozen-artefact check reported 0 mismatches before and after both runs, and `git status` shows no change to any tracked file.

**How to read "within tolerance" with a relative difference near 2e-16.** That is one unit in the last place of a double. The stored forecasts and the hourly data are CSV text that pandas re-reads with its default fast float parser, which can move a value by one such unit; the recomputed series therefore differs from the stored `y_true` by up to 1.6e-16 relative, and the baselines (which copy observed values) inherit it. It is round-trip noise, not a modelling difference. Only the verdict `IDENTICAL` requires bit equality, which is why some groups say "within tolerance" although their forecast columns match exactly (all Chronos-2 groups: relative difference 0).

## Conclusions

* The stored **baseline forecasts are reproduced exactly (up to CSV round-trip noise) for every row**, and this is now guarded permanently by a unit test (`tests/test_reproduction.py`, 3 zones x 3 periods).
* The **Chronos-2 primary forecasts and quantiles for the whole validation and test blocks are reproduced bit-for-bit** on the original machine (same GPU, library versions, context length and batch composition). Chronos-2 inference is deterministic here, so the Phase 2 headline (3.43 % test WAPE) is not the result of run-to-run randomness on this hardware.
* **LightGBM** (`deterministic=True`, fixed seed) reproduces to 2e-16 relative in the original environment **and across a library upgrade** (LightGBM 4.5.0 -> 4.7.0, NumPy 2.0.2 -> 2.5.4, pandas 2.2.3 -> 2.3.3).
* This supports "the stored files come from this code and these data". It does **not** show that a different GPU or PyTorch build gives the same Chronos-2 numbers.

## Defect found while writing the check (fixed before the recorded runs)

The first version of `verdict` required the observed `y_true` to agree exactly; the new baseline unit test failed on the 1-ulp round-trip noise above. The rule now requires `y_true` to agree to the same tolerance as the forecasts. The forecast tolerances listed above were not changed.

## Not covered (not claimed)

* The other LightGBM refits (87 of 93 per-zone refits, including the whole warm-up block and later weeks of validation and test), the other LightGBM variants (`S1`, `S2`, no-Ramadan, flipped target), the LightGBM quantile-regression forecasts and the other Chronos-2 modes (`C0`, `C2`) and the warm-up block.
* `intervals.csv.gz` (conformal and native intervals): not recomputed here. Phase 3A's masking audit and the unit tests cover the conformal procedure; native intervals are the Chronos-2 / LightGBM quantiles above.
* The Optuna tuning, the model selection and a full re-run of `run_phase2.py` (about one hour); those stages would overwrite the frozen files and were not run.
* Other hardware, other PyTorch versions, Linux/macOS, Python versions other than 3.13.0.

## Commands

```bash
python scripts/check_reproduction.py --stage baselines lgbm --out reports/reproduction/clean_env_cpu.json              # light environment, about 20 s
python scripts/check_reproduction.py --stage baselines lgbm chronos --out reports/reproduction/original_env_gpu.json   # heavy environment + GPU, about 10 min
python -m pytest -q tests/test_reproduction.py                                                                         # helper tests + baseline guard
```
Options: `--lgbm-blocks N` (weekly refits per period, default 1), `--zones`, `--lgbm-periods`, `--chronos-periods`. Exit code 1 if any group `DIFFERS` or any frozen artefact changed.
