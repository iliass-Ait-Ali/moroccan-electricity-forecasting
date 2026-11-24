# Architecture

*Written for: an engineer or interviewer who wants to understand how the project is put together, where time discipline is enforced, and what runs where, before reading the code.*

## 1. Data flow

```mermaid
flowchart LR
    subgraph Source
        UCI["UCI dataset 849<br/>10-minute CSV, SHA-256 pinned"]
    end
    subgraph Prepare["Prepare (Phase 1)"]
        DL["data_loader<br/>download + checksum"]
        VAL["data_validation<br/>schema, gaps, clock, outlier flags"]
        PRE["preprocessing<br/>hourly means, verified"]
        CAL["calendar_features<br/>holidays + Ramadan, coverage guard"]
    end
    subgraph Model["Backtest (Phase 2)"]
        FEAT["features<br/>(issue, step) table, leakage-safe"]
        BT["backtest<br/>weekly refits, purging"]
        M["models: seasonal naive, LightGBM<br/>chronos_model: Chronos-2 zero-shot"]
        INT["intervals<br/>rolling conformal"]
    end
    subgraph Stored["Stored artefacts (tracked, SHA-256 frozen)"]
        HOURLY[("data/processed/<br/>tetouan_hourly.csv")]
        FC[("data/processed/forecasts/<br/>*.csv.gz")]
        SEL[("reports/phase2/<br/>selection.json, params")]
    end
    subgraph Analyse["Analyse (Phase 3A, M4, M7)"]
        AUD["audit, diagnostics,<br/>peak_decision"]
        REP["reporting (M4)"]
        EXP["explain (M7)"]
        TAB[("reports/phase3a/tables,<br/>reports/m4, reports/m7")]
    end
    subgraph Use["Use"]
        FCAST["forecast() (M6)<br/>validated entry point"]
        BEY[("reports/m8<br/>not-evaluated forecast")]
        APP["Streamlit app<br/>app_data + viz, 8 pages"]
    end
    UCI --> DL --> VAL --> PRE --> HOURLY
    CAL --> PRE
    HOURLY --> FEAT --> BT --> M --> FC
    CAL --> FEAT
    M --> INT --> FC
    BT --> SEL
    FC --> AUD --> TAB
    FC --> REP --> TAB
    HOURLY --> EXP --> TAB
    SEL --> FCAST
    HOURLY --> FCAST --> BEY
    FC --> APP
    TAB --> APP
    BEY --> APP
    SEL --> APP
```

The dashboard sits at the end of the chain and **never runs a model**: it reads tracked files only. Everything left of the stored artefacts is reproducible from the raw file (`scripts/run_phase2.py`), but re-running it overwrites frozen files, so `scripts/check_reproduction.py` recomputes a subset read-only instead (M3).

## 2. Where time discipline is enforced

| Rule | Enforced in | Tested by |
|---|---|---|
| A feature for issue time `t` uses only hourly bins up to `t - 1h`; a same-hour lag `L` is used for step `h` only if `L >= h` | `features.build_feature_table` | truncation test (`test_features.py`), `audit_feature_truncation.csv` (0 changed rows of 17,136) |
| Training targets lie strictly before the refit time | `backtest.training_rows` | `test_backtest_metrics.py`, end-to-end garbage-after-issue test |
| Chronos-2 context ends at `t - 1h`; future covariates are calendar-only | `chronos_model.chronos_forecasts` | `audit_chronos_inputs.csv` |
| Conformal calibration uses only forecasts whose 48 h were fully observed at `t` | `intervals.rolling_conformal` | `audit_conformal_masking.csv` (identical when later outcomes are hidden) |
| New input must end at `t - 1h`; later data are rejected, not dropped | `forecast.validate_history` (M6) | `test_forecast_validation.py` |
| Holiday flags exist only where the calendar is verified | `calendar_features.check_calendar_coverage` (M5) | `test_config.py` |
| Model choices come from validation only; the test block was forecast once | `run_phase2.py` stage order, `selection.json` | frozen hashes (`test_diagnostics_frozen.py`), M4 report |

## 3. Configuration

`src/moroccan_energy/config.py` is the single source for the backtest periods, horizon (48), zones, issue hour, refit block length and project paths (M5). The block boundaries are frozen protocol values: `tests/test_config.py` pins them to the literal Phase 2 values and to the issue days present in the stored forecasts, and fails if a literal boundary reappears anywhere else in `src/`, `scripts/` or `app/`. Tuned hyper-parameters and the model selection live in `reports/phase2/*.json` and are read, never written, by everything after Phase 2.

## 4. Environments and deployment

| Environment | Install | Runs |
|---|---|---|
| Light | `pip install -r requirements.txt` (= `-e .[app,forecast,test]`) | dashboard, all tests (Chronos-2 parity test skips), `forecast()` for the baseline and LightGBM, M4/M7 scripts |
| Heavy | `pip install -r requirements-research.txt` + cached `amazon/chronos-2` weights | Phase 2 re-runs, Chronos-2 forecasts, M8 script, notebooks |
| Docker | `docker build -t moroccan-energy-dashboard .` | dashboard only (Python 3.13-slim, light dependencies pinned to `requirements-tested-clean-env.txt`, non-root user, health check on `/_stcore/health`) |
| CI | `.github/workflows/ci.yml` | pytest on Python 3.11 and 3.13; notebook syntax check plus execution of notebook 03; Docker build plus health check |

## 5. Tests at a glance

`python -m pytest -q` runs the whole suite (about two minutes on the development laptop). It covers loading and checksum, validation, hourly aggregation, calendar and coverage guard, feature leakage, backtest purging, metrics, conformal validity, audit utilities, peak-alert logic, reproduction of the stored baselines, the all-blocks report, explainability methods, `forecast()` validation and parity, and every dashboard page (rendering, labelling, separation of the not-evaluated forecast). The 19 frozen artefacts are re-hashed by `tests/test_diagnostics_frozen.py`.
