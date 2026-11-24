# Final check after M4-M10 (2026-11-24)

*Written for: a reviewer who wants to know whether the finished repository installs and passes its checks from scratch, and what was not verified.*

## Fresh clone, fresh environment

Commit `afc0c47` (M10) cloned into an empty folder. New virtual environment with Python 3.13.0 on Windows 11 and `include-system-site-packages = false`. Installed with `pip install -r requirements.txt` (light environment), which resolved NumPy 2.5.5, pandas 2.3.3, LightGBM 4.7.0, scikit-learn 1.9.1, SciPy 1.18.1, Streamlit 1.67.0 and Plotly 5.24.1.

| Step | Command | Result |
|---|---|---|
| Tests, no raw data | `python -m pytest -q` | **193 passed, 5 skipped**: 3 need the raw UCI file, 1 needs the smart-meter files, 1 needs the research extra (Chronos-2) |
| Raw UCI file | `python -m moroccan_energy.data_loader` | downloaded, SHA-256 `ca8b2f30...ae3a40` OK |
| Smart-meter audit | `python scripts/audit_smart_meter.py` | 4 files downloaded, both checksums OK; regenerated `reports/m10/` **byte-identical** to the committed tables |
| Tests, with both datasets | `python -m pytest -q` | **197 passed, 1 skipped** (Chronos-2 parity, research extra not installed) |
| Reproduction | `python scripts/check_reproduction.py --stage baselines lgbm` | 33 groups (6 identical, 27 within tolerance), none differs; frozen artefacts 0 mismatches |
| Notebooks | `pip install matplotlib seaborn ipykernel nbclient nbformat`, then `python scripts/check_notebooks.py --syntax --execute notebooks/03_audit_and_zone3_diagnostics.ipynb` | syntax OK for 3 notebooks; notebook 03 executed, 15 code cells, 0 errors, 38 s. With matplotlib 3.11.2 the six `3a_*.png` figures are rewritten with small layout differences (known, see README); no table or number changes |
| Tracked files after all steps | `git status` | only the six figures above modified (notebook execution); nothing under `data/processed/`, `reports/phase2/`, `reports/phase3a/tables/`, `reports/m4/`, `reports/m7/`, `reports/m8/` or `reports/m10/` changed |

## Original development environment (`.venv`, GPU)

`python -m pytest -q`: **198 passed** (including the Chronos-2 parity test of `forecast()`; relative difference about 1e-7). M5 refactor check: `scripts/run_phase3a.py` regenerated every Phase 3A table byte-identically.

## Docker (M9)

Docker 29.8.1 (Docker Desktop, Windows): `docker build` succeeded (image 1.37 GB). The container answered `/_stcore/health` with 200, and a headless browser visited all eight pages with no Streamlit exception or error box. It loaded 332,640 stored forecast rows, 41 tables and the 432-row M8 forecast.

## Not verified

* The GitHub Actions workflow has **not run on GitHub** (no remote). Its steps were run locally as above, on Windows and Python 3.13 only, not on `ubuntu-latest` or Python 3.11.
* The Chronos-2 rows of the M8 forecast were generated once, on the original GPU machine. A clean environment cannot regenerate them without the research extra and the weights.
* No full re-run of `scripts/run_phase2.py` (it would overwrite the frozen artefacts); see `reports/reproduction_check.md` for what M3 covered.
