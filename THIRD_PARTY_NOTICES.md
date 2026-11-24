# Third-party material and what the MIT licence does (not) cover

The MIT [`LICENSE`](LICENSE) covers the **original code and documentation written for this project** (`src/`, `app/`, `scripts/`, `tests/`, the code and
prose of the notebooks, the READMEs and the report texts). It does **not** relicense anything below. Each item stays under the terms of its own owner.

*Reviewed 2026-11-03 by reading the tracked files and the sources named here. This is an engineering review, not legal advice.*

| Material | Where it appears in this repository | Terms | What you must do |
|---|---|---|---|
| **Power Consumption of Tetouan City** (UCI dataset 849; Salam & El Hibaoui) | Not tracked in raw form (`data/raw/` is git-ignored; fetched by `python -m moroccan_energy.data_loader`). **Derived files are tracked:** `data/processed/tetouan_hourly.csv` (hourly means of the raw series plus calendar columns), the `y_true` columns of `data/processed/forecasts/*.csv.gz`, tables, figures and notebook outputs in `reports/` and `notebooks/` | The UCI page (read 2026-11-03) states: "licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license"; the only condition named is attribution. The metadata file saved in `data/raw/uci_849_metadata.json` contains no licence field, so the UCI page is the only source of this statement | Credit the dataset (citation below) when reusing the data or derived files. The derived data files are **not** MIT-licensed; they remain CC BY 4.0 material |
| **Chronos-2** (`amazon/chronos-2`) | No weights are tracked or redistributed; the weights are downloaded by the Chronos library at run time. The stored Chronos-2 *forecasts* (`data/processed/forecasts/chronos_*.csv.gz`, `intervals.csv.gz`) are numerical model outputs | The model page on Hugging Face (read 2026-11-03) declares "License: apache-2.0". The licence file of the model repository was not inspected separately | Use of the weights is governed by their licence. This project makes no claim over the weights |
| **Python packages** (NumPy, pandas, SciPy, Streamlit, Plotly, LightGBM, scikit-learn, pytest, ...; optionally PyTorch, `chronos-forecasting`, Optuna, matplotlib, seaborn, Jupyter) | Not vendored; installed from PyPI | Each package has its own licence | Standard for any dependent project; licences of the installed packages were not audited |
| **High-Resolution Load Dataset from Smart Meters Across Various Cities in Morocco** (Bensalah, Zenodo 16423697), audited in M10 | Not tracked in raw form (`data/external/smart_meter_morocco/*.csv` is git-ignored; fetched by `scripts/audit_smart_meter.py`). **Derived aggregates are tracked** in `reports/m10/` (counts, timestamps of irregular steps, summary statistics, profile-shift results) | Zenodo metadata (read 2026-11-24): CC BY 4.0 | Credit the dataset: Bensalah, M. (2025), Zenodo, DOI 10.5281/zenodo.16423697. The `reports/m10/` tables are not MIT-licensed |
| **Moroccan holiday and Ramadan dates 2017 (and January 2018)** | `src/moroccan_energy/calendar_features.py` (dates only, with the press and Wikipedia URLs they were checked against) | Calendar facts; no article text is copied | None |
| **Reference to the original paper** | README, `data/raw/SOURCE.md` | Citation only | None |

## Citation to keep with the data

Salam, A. & El Hibaoui, A. (2018). *Comparison of Machine Learning Algorithms for the Power Consumption Prediction - Case Study of Tetouan City.* 6th International Renewable and
Sustainable Energy Conference (IRSEC), IEEE, pp. 1-5. Dataset: Power Consumption of Tetouan City, UCI Machine Learning Repository, DOI [10.24432/C5B034](https://doi.org/10.24432/C5B034).

## Review of the tracked artefacts

* **Nothing third-party is vendored**: no copied source files, fonts, images, model weights or raw dataset files are tracked (checked by listing tracked archive, font and weight file types and by searching the sources for copyright or licence notices).
* **Derived data** (hourly dataset, forecast files, tables, figures, screenshots, notebook outputs) reproduce values or aggregates of the CC BY 4.0 dataset. Redistribution is allowed with attribution; they are therefore documented as *not* MIT.
* **Personal information.** `notebooks/01_data_understanding_eda.ipynb` contains three saved log lines with absolute local paths that include the author's Windows user-directory name. They are harmless for licensing but may be unwanted in a public repository (open decision, not changed in this milestone).
* The dataset holds zone-level aggregate readings of three unnamed Tetouan zones; the source does not describe any individual-consumer data.
