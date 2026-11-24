"""Hourly aggregation, anomaly flagging and leakage-aware evaluation windows.

Units and aggregation (why *mean*, not *sum*)
---------------------------------------------
The zone columns are power readings sampled every 10 minutes (assumed kW; UCI does not state
the unit). Power is a rate. The average of the six 10-minute power readings in an hour is the
hour's *average demand* in kW, and numerically equals the energy used in that hour in kWh
(kW x 1 h). Summing the six readings would give kW x 6, which is neither power nor energy.
Weather variables are state variables (temperature, humidity, wind, irradiance) and are also
averaged.

Time-stamp convention
---------------------
The source does not say whether a 10-minute stamp marks the start or the end of its
measurement interval. We assume *left-labelled* intervals: hour ``H:00`` is built from the six
stamps ``H:00 ... H:50``. If stamps actually mark interval ends, every hourly value is shifted by
~10 minutes of content, which is immaterial for 24-48 h forecasting but should be known.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import display_path
from .data_loader import WEATHER_COLUMNS, ZONE_COLUMNS
from .data_validation import local_outlier_mask

logger = logging.getLogger(__name__)

OBS_PER_HOUR = 6  # 60 min / 10 min
HOURLY_MAX_SUFFIX = "_max_10min"


def to_hourly(df: pd.DataFrame, min_obs: int = OBS_PER_HOUR) -> pd.DataFrame:
    """Aggregate a 10-minute frame to a complete hourly grid.

    Parameters
    ----------
    df
        Frame with a sorted, unique, naive ``DatetimeIndex`` and the zone / weather columns.
    min_obs
        Minimum number of valid 10-minute readings an hour needs for its value to be kept.
        The default (6) keeps only complete hours; hours below the threshold become NaN rather
        than a biased average of a partial hour.

    Returns
    -------
    DataFrame indexed by the hour start (``H:00`` covers [H:00, H+1h)), with
    * zone / weather columns: mean of the valid 10-minute readings (zones: average kW),
    * ``<zone>_max_10min``: highest 10-minute reading inside the hour (intra-hour peak),
    * ``n_obs``: number of 10-minute rows present for that hour (0-6).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must have a DatetimeIndex")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("Index must be sorted and unique before aggregation")
    if not 1 <= min_obs <= OBS_PER_HOUR:
        raise ValueError(f"min_obs must be in [1, {OBS_PER_HOUR}]")

    cols = [c for c in ZONE_COLUMNS + WEATHER_COLUMNS if c in df.columns]
    rs = df[cols].resample("1h", label="left", closed="left")
    mean = rs.mean()
    valid = rs.count()
    mean = mean.where(valid >= min_obs)

    peaks = rs[ZONE_COLUMNS].max().where(valid[ZONE_COLUMNS] >= min_obs)
    peaks.columns = [c + HOURLY_MAX_SUFFIX for c in ZONE_COLUMNS]

    n_obs = pd.Series(1, index=df.index).resample("1h", label="left", closed="left").sum().astype(int)
    out = pd.concat([mean[ZONE_COLUMNS], peaks, mean[WEATHER_COLUMNS], n_obs.rename("n_obs")], axis=1)
    out.index.name = "timestamp"
    logger.info("Hourly frame: %d hours, %d with NaN zone values", len(out), int(out[ZONE_COLUMNS].isna().any(axis=1).sum()))
    return out


def verify_hourly_aggregation(raw: pd.DataFrame, hourly: pd.DataFrame, n_samples: int = 200, seed: int = 0) -> dict[str, bool]:
    """Independent checks that the hourly frame is a faithful, leak-free summary of ``raw``.

    * ``index_regular_hourly``: unique, sorted, exactly 1-hour steps.
    * ``all_rows_counted_once``: ``n_obs`` sums to the number of raw rows (nothing duplicated or lost).
    * ``energy_conserved``: for complete hours, sum(hourly mean kW x 1 h) == sum(raw kW x 10/60 h) per zone.
    * ``hours_use_only_their_own_interval``: for random hours, recompute the mean with an explicit
      [H, H+1h) mask on the raw data and compare. A value built from any other row would differ.
    * ``max_not_below_mean``: each hour's 10-minute maximum is >= its mean.
    """
    checks: dict[str, bool] = {}
    idx = hourly.index
    steps = idx.to_series().diff().dropna()
    checks["index_regular_hourly"] = bool(idx.is_monotonic_increasing and idx.is_unique and (steps == pd.Timedelta("1h")).all())
    checks["all_rows_counted_once"] = int(hourly["n_obs"].sum()) == len(raw)

    complete = hourly["n_obs"] == OBS_PER_HOUR
    complete_hours = hourly.index[complete]
    raw_complete = raw[raw.index.floor("1h").isin(complete_hours)]
    checks["energy_conserved"] = all(
        np.isclose(hourly.loc[complete, z].sum() * 1.0, raw_complete[z].sum() * (10 / 60), rtol=1e-9)
        for z in ZONE_COLUMNS
    )

    rng = np.random.default_rng(seed)
    pool = complete_hours
    sample = rng.choice(pool, size=min(n_samples, len(pool)), replace=False)
    ok = True
    for h in pd.to_datetime(sample):
        window = raw[(raw.index >= h) & (raw.index < h + pd.Timedelta("1h"))]
        for c in ZONE_COLUMNS + WEATHER_COLUMNS:
            ok &= bool(np.isclose(window[c].mean(), hourly.at[h, c], rtol=1e-12, atol=1e-12))
    checks["hours_use_only_their_own_interval"] = ok

    checks["max_not_below_mean"] = all(
        bool(((hourly[z + HOURLY_MAX_SUFFIX] - hourly[z]).dropna() >= -1e-9).all()) for z in ZONE_COLUMNS
    )
    return checks


def add_anomaly_flags(df: pd.DataFrame, columns: list[str] | None = None, rel_threshold: float = 0.15, window: int = 7) -> pd.DataFrame:
    """Return boolean ``<col>_anomaly`` columns marking short spikes/dips; values are NOT altered.

    A point is flagged when it differs by more than ``rel_threshold`` (default 15 %) from the
    median of the surrounding ``window`` readings. See ``data_validation.local_outlier_mask``.
    """
    columns = ZONE_COLUMNS if columns is None else columns
    flags = pd.DataFrame({f"{c}_anomaly": local_outlier_mask(df[c], rel_threshold, window) for c in columns}, index=df.index)
    return flags


def rolling_origin_windows(
    index: pd.DatetimeIndex,
    first_issue: str | pd.Timestamp,
    last_issue: str | pd.Timestamp,
    horizon_hours: int = 48,
    step_hours: int = 24,
) -> pd.DataFrame:
    """Forecast-issue schedule for rolling-origin evaluation on an hourly index.

    A forecast is *issued* at ``issue_time``. Hourly bins are labelled by their start, so the bin
    labelled ``H`` is only complete at ``H + 1h``; the latest usable observation at ``issue_time`` is
    therefore the bin ``issue_time - 1h``. The targets are the bins
    ``issue_time ... issue_time + horizon - 1h``. Only issue times whose whole target window lies
    inside ``index`` are returned.

    Columns: ``issue_time, last_observed_bin, first_target_bin, last_target_bin``.
    """
    first_issue, last_issue = pd.Timestamp(first_issue), pd.Timestamp(last_issue)
    if first_issue > last_issue:
        raise ValueError("first_issue must not be after last_issue")
    issues = pd.date_range(first_issue, last_issue, freq=f"{step_hours}h")
    horizon = pd.Timedelta(hours=horizon_hours)
    one_h = pd.Timedelta("1h")
    rows = []
    for t in issues:
        last_target = t + horizon - one_h
        if t - one_h < index.min() or last_target > index.max():
            continue
        rows.append(
            {
                "issue_time": t,
                "last_observed_bin": t - one_h,
                "first_target_bin": t,
                "last_target_bin": last_target,
            }
        )
    return pd.DataFrame(rows)


def save_dataframe(df: pd.DataFrame, path: Path | str) -> Path:
    """Write ``df`` to CSV with an ISO-8601 ``timestamp`` index and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="timestamp", date_format="%Y-%m-%d %H:%M:%S")
    logger.info("Wrote %s (%d rows)", display_path(path), len(df))
    return path


def load_processed(path: Path | str) -> pd.DataFrame:
    """Read a CSV written by :func:`save_dataframe` back with its DatetimeIndex."""
    df = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
    if "holiday_name" in df:  # empty strings are written for non-holidays and read back as NaN
        df["holiday_name"] = df["holiday_name"].fillna("")
    return df
