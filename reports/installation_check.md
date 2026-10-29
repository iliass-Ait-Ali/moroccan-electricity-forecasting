# Clean-environment installation check (milestone M1)

*Written for: anyone who needs to know what was actually run to claim that the project installs and passes its tests from a clean state. Date of the run: 2026-10-29.*

## What was tested

A fresh `git clone` of the repository (commit `7878434`, code and packaging identical to the commit that adds this file) into an empty directory, and a brand-new virtual environment.

| Item | Value |
|---|---|
| OS / Python | Windows 11 (10.0.26300) / CPython 3.13.0 (the only interpreter tested) |
| Virtual environment | `python -m venv <dir>`; `pyvenv.cfg` has `include-system-site-packages = false`; before the install `pip list` contained only `pip` |
| Installed packages | 50 (see [`../requirements-tested-clean-env.txt`](../requirements-tested-clean-env.txt)); no PyTorch, no Chronos-2, no Optuna, no Jupyter |
| Key versions | numpy 2.5.4, pandas 2.3.3, scipy 1.18.1, streamlit 1.66.1, plotly 5.24.1, lightgbm 4.7.0, scikit-learn 1.9.1, pytest 9.2.0 |

## Exact commands and results

```text
git clone <repository> <dir> && cd <dir>
python -m venv <venv>
<venv>/Scripts/python -m pip install -r requirements.txt        # exit 0
<venv>/Scripts/python -m pip check                               # "No broken requirements found."

<venv>/Scripts/python -m pytest -q -rs                           # raw data absent:  127 passed, 3 skipped
<venv>/Scripts/python -m moroccan_energy.data_loader             # "Checksum OK (ca8b2f30...ae3a40)"
<venv>/Scripts/python -m pytest -q -rs                           # raw data present: 130 passed (3,744 DeprecationWarnings, 0 failures, 0 skips)

<venv>/Scripts/python -m streamlit run app/streamlit_app.py --server.port 8767
curl http://localhost:8767/_stcore/health                        # "ok" (HTTP 200); GET / -> HTTP 200; no traceback or error in the server log
```

* The 3 skips without raw data are `tests/test_data_loader.py:72`, `tests/test_data_validation.py:169` and `tests/test_preprocessing.py:98` (they need the raw UCI CSV, which is git-ignored).
* **Import test:** all 7 application modules (`ui` and the six views) import. 16 of 17 library modules import in the light environment; `moroccan_energy.plotting` needs matplotlib (the `notebooks` extra). `chronos_model.py` imports PyTorch/Chronos only inside `load_pipeline()`, so it imports without them.
* **Dashboard rendering:** the health check shows the server starts; the rendering of all six pages is covered by the AppTest-based tests in `tests/test_app_smoke.py`, which are among the 130 passing tests. A browser session was not driven in this check.
* The 130 tests equal the 130 that passed before this change in the maintainer's older environment (`.venv`, created with `--system-site-packages`; pandas 2.2.3, numpy 2.0.2, streamlit 1.40.1).

## Installation defects found and fixed

1. `streamlit` was not declared anywhere (`requirements.txt` listed Plotly "reserved for the interactive Phase 3 app"); it had only worked because the old virtual environment inherited it from the system Python.
2. In the first clean install (LightGBM 4.7.0) 2 tests failed with `LightGBMError: scikit-learn is required for lightgbm.sklearn`: scikit-learn is not a hard dependency of LightGBM, so it is now declared in the `forecast` extra. After that fix the suite passed completely (130 / 130).
3. `pyproject.toml` declared no dependencies at all and still described "Phase 1"; `requirements.txt` mixed light and heavy (PyTorch, Chronos-2, Jupyter) dependencies.

## Integrity of the existing results (no regression)

* `reports/phase3a/frozen_artifacts.json`: 19 SHA-256 hashes checked independently of pytest in the clone: **0 mismatches** (also covered by `tests/test_diagnostics_frozen.py`).
* SHA-256 of every file under `data/` (except the git-ignored raw/interim data), `reports/` and `notebooks/` (a snapshot of 124 files taken before any change, including raw and interim files) compared with the clone: **0 differences**. The working tree of the maintainer's copy is also identical to that snapshot. No forecast, metric table, figure, notebook or frozen checksum was modified.
* The three headline test-block WAPE values were recomputed in the clean environment from `data/processed/forecasts/*.csv.gz`: Chronos-2 `C1` 3.428 %, LightGBM `S0` 4.198 %, `snaive_mean7` 5.075 %; the largest difference from `reports/phase2/test_mean_wape.csv` is 9e-16.
* The forecasts were **not regenerated** (no Phase 2 or Chronos-2 re-run).

## Not covered by this check

Python 3.11 / 3.12, Linux, macOS; the heavy environment (`requirements-research.txt`, PyTorch and Chronos-2); executing the notebooks (not modified; notebook 03 is known to contain two failing cells); a re-run of Phase 2 or Phase 3A scripts; an interactive browser session of the dashboard.
