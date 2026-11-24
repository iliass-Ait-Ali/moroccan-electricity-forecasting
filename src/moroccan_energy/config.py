"""Single source of truth for the backtest protocol and the project paths (M5).

Before M5 the block boundaries were written out in three places (``scripts/run_phase2.py``, ``app_data.py`` and
``audit.py``). They are frozen protocol values: changing them would change which days are "test" and would no longer
match the stored forecasts, so ``tests/test_config.py`` pins them to the literal Phase 2 values and to the issue
days actually present in ``data/processed/forecasts/``.

A plain Python module is used rather than YAML so that the light environment needs no extra parser and the values
are importable, typed and testable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Paths (derived from this file, never from the user's machine layout)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
HOURLY_CSV = PROCESSED_DIR / "tetouan_hourly.csv"
FORECASTS_DIR = PROCESSED_DIR / "forecasts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PHASE2_REPORT_DIR = REPORTS_DIR / "phase2"
PHASE3A_TABLES_DIR = REPORTS_DIR / "phase3a" / "tables"


def display_path(path: Path | str) -> str:
    """Path as it should appear in logs and saved notebook outputs: relative to the repository when inside it.

    Absolute paths would record the local machine layout (including the user-directory name) in committed outputs.
    Paths outside the repository are shown by file name only.
    """
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name

# --------------------------------------------------------------------------- #
# Forecasting problem
# --------------------------------------------------------------------------- #
ZONES: tuple[str, ...] = ("zone_1", "zone_2", "zone_3")
HORIZON = 48  # hourly steps per forecast
ISSUE_HOUR = 0  # forecasts are issued every day at 00:00 (file clock)
REFIT_BLOCK_DAYS = 7  # weekly refits in the rolling-origin backtest

# Issue-day ranges (inclusive) of the three backtest blocks. FROZEN: see module docstring.
PERIODS: dict[str, tuple[str, str]] = {
    "warmup": ("2017-06-01", "2017-08-30"),  # development / calibration history
    "val": ("2017-09-01", "2017-10-30"),  # all tuning and model selection
    "test": ("2017-11-01", "2017-12-29"),  # one-shot forecasts after the selection was frozen (now a *used* holdout, see M4)
}
PERIOD_START: dict[str, str] = {k: v[0] for k, v in PERIODS.items()}


def issue_days(period: str) -> pd.DatetimeIndex:
    """Daily issue times (00:00) of one backtest block."""
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}; expected one of {list(PERIODS)}")
    a, b = PERIODS[period]
    return pd.date_range(a, b, freq="1D") + pd.Timedelta(hours=ISSUE_HOUR)
