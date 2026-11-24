"""Leakage-safe features for direct multi-horizon day-ahead forecasting.

One row = one (issue time ``t``, step ``h``) pair for one zone; the row's target is the load of the
hour ``T = t + (h - 1) h`` (``h = 1 ... 48``). The hourly bin labelled ``H`` is complete at ``H + 1h``,
so the latest observation available at issue time is bin ``t - 1h``.

Information rules (verified by ``tests/test_features.py`` with a truncation test):

* **calendar / sun features of the target hour** are deterministic or officially announced: allowed;
* **load history** uses only positions <= ``p - 1`` (``p`` = position of ``t``); a lag ``L`` is used for
  step ``h`` only if ``L >= h``: "same hour on the last available day" is ``y[T - 24*ceil(h/24)]``;
* **S1 weather** is observed weather up to ``t - 1h`` (deployable);
* **S2 weather** is the *observed* weather at the target hour: an oracle that is NOT available in production.
  It is returned in separate columns and must be reported as an upper bound only.

Month and day-of-year are deliberately NOT features: with a single year of data they would let a tree
memorise 2017 and cannot extrapolate to unseen months. Seasonality enters through the sunset time
(which repeats between, e.g., January and November) and through the recent level of the load.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar_features import check_calendar_coverage, holiday_dates
from .config import HORIZON
from .data_validation import sunset_hour_utc

MIN_ORIGIN_POS = 216  # first usable issue position: 9 days of history (needs 7 + 2 days of same-hour lags)
FILE_CLOCK_OFFSET_H = 1.0  # file clock = UTC+1 (notebook 01, section 5.4)

CALENDAR_COLS = [
    "hour_T", "dow_T", "is_weekend_T", "is_holiday_T", "pre_holiday_T", "post_holiday_T",
    "sunset_hour", "rel_sunset", "h", "issue_hour", "day_offset",
]
RAMADAN_COLS = ["is_ramadan_T", "ramadan_day_T"]
HISTORY_COLS = [
    "last_obs", "mean_24", "mean_168", "std_24", "max_24", "min_24",
    "same_hour_last", "same_hour_mean7", "lag_168",
    "src_is_weekend", "src_is_holiday", "lag168_is_holiday",
]
LEVEL_COLS = ["last_obs", "mean_24", "std_24", "max_24", "min_24", "same_hour_last", "same_hour_mean7", "lag_168"]
WEATHER_S1_COLS = ["temp_last", "temp_mean24", "temp_trend24", "hum_last"]
WEATHER_ORACLE_COLS = ["temp_T", "hum_T"]
META_COLS = ["zone", "issue_time", "issue_pos", "target_time", "target_pos", "y", "scale"]

SCENARIOS = {
    "S0": CALENDAR_COLS + HISTORY_COLS,
    "S1": CALENDAR_COLS + HISTORY_COLS + WEATHER_S1_COLS,
    "S2": CALENDAR_COLS + HISTORY_COLS + WEATHER_ORACLE_COLS,  # oracle: not deployable
}


def scenario_columns(scenario: str, use_ramadan: bool = True) -> list[str]:
    """Feature columns of a weather scenario ('S0', 'S1', 'S2'), optionally with the Ramadan features."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {list(SCENARIOS)}")
    cols = list(SCENARIOS[scenario])
    if use_ramadan:
        cols = cols + RAMADAN_COLS
    return cols


def _window_mean(cs: np.ndarray, p: np.ndarray, w: int) -> np.ndarray:
    """Mean of the ``w`` values ending at position p-1, from a zero-prefixed cumulative sum."""
    return (cs[p] - cs[p - w]) / w


def build_feature_table(
    hourly: pd.DataFrame,
    zone: str,
    horizon: int = HORIZON,
    issue_positions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build the (issue, step) feature table for one zone.

    Parameters
    ----------
    hourly
        Hourly frame as saved by notebook 01 (zone columns, ``temperature``, ``humidity``, calendar columns).
        Values at positions >= ``p`` are never read as features for an issue at position ``p`` (except the
        oracle ``S2`` columns, which read the weather at the target hour on purpose).
    issue_positions
        Positions (integers into ``hourly``) of the issue times. Default: every hour from ``MIN_ORIGIN_POS``.
        Rows whose target lies beyond the end of the data are dropped.
    """
    n = len(hourly)
    idx = hourly.index
    y = hourly[zone].to_numpy(dtype=float)
    temp = hourly["temperature"].to_numpy(dtype=float)
    hum = hourly["humidity"].to_numpy(dtype=float)

    dates = pd.Series(idx.normalize(), index=idx)
    # pre/post-holiday flags look one day beyond each end of the frame: those days must be covered too
    check_calendar_coverage([idx[0].normalize() - pd.Timedelta(days=1), idx[-1].normalize() + pd.Timedelta(days=1)])
    hol_dates = holiday_dates()
    is_hol = dates.isin(hol_dates).to_numpy()
    pre_hol = (dates + pd.Timedelta(days=1)).isin(hol_dates).to_numpy()
    post_hol = (dates - pd.Timedelta(days=1)).isin(hol_dates).to_numpy()
    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()
    is_weekend = (dow >= 5).astype(float)
    is_ram = hourly["is_ramadan"].to_numpy(dtype=float)
    ram_day = hourly["ramadan_day"].to_numpy(dtype=float)
    sunset = sunset_hour_utc(idx.dayofyear.to_numpy()) + FILE_CLOCK_OFFSET_H
    day_number = (idx.normalize() - idx[0].normalize()).days.to_numpy()

    p_all = np.arange(MIN_ORIGIN_POS, n) if issue_positions is None else np.asarray(issue_positions, dtype=int)
    if (p_all < MIN_ORIGIN_POS).any():
        raise ValueError(f"issue positions must be >= {MIN_ORIGIN_POS} (need {MIN_ORIGIN_POS} hours of history)")
    steps = np.arange(1, horizon + 1)
    p = np.repeat(p_all, horizon)
    h = np.tile(steps, len(p_all))
    q = p + h - 1
    keep = q < n
    p, h, q = p[keep], h[keep], q[keep]

    # --- history features (positions <= p-1 only) -------------------------------------------------
    y_nan0 = np.nan_to_num(y, nan=0.0)
    cs = np.concatenate([[0.0], np.cumsum(y_nan0)])
    ys = pd.Series(y)
    r24 = ys.rolling(24)
    std24, max24, min24 = r24.std().to_numpy(), r24.max().to_numpy(), r24.min().to_numpy()
    tcs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(temp, nan=0.0))])

    k = np.ceil(h / 24).astype(int)  # number of whole days back to the latest same-hour observation
    src = q - 24 * k
    same_mean7 = np.mean([y[q - 24 * (k + j)] for j in range(7)], axis=0)

    feats = {
        "last_obs": y[p - 1],
        "mean_24": _window_mean(cs, p, 24),
        "mean_168": _window_mean(cs, p, 168),
        "std_24": std24[p - 1],
        "max_24": max24[p - 1],
        "min_24": min24[p - 1],
        "same_hour_last": y[src],
        "same_hour_mean7": same_mean7,
        "lag_168": y[q - 168],
        "src_is_weekend": is_weekend[src],
        "src_is_holiday": is_hol[src].astype(float),
        "lag168_is_holiday": is_hol[q - 168].astype(float),
        # --- known-future calendar / sun features of the target hour ------------------------------
        "hour_T": hour[q].astype(float),
        "dow_T": dow[q].astype(float),
        "is_weekend_T": is_weekend[q],
        "is_holiday_T": is_hol[q].astype(float),
        "pre_holiday_T": pre_hol[q].astype(float),
        "post_holiday_T": post_hol[q].astype(float),
        "is_ramadan_T": is_ram[q],
        "ramadan_day_T": ram_day[q],
        "sunset_hour": sunset[q],
        "rel_sunset": hour[q] + 0.5 - sunset[q],
        "h": h.astype(float),
        "issue_hour": hour[p].astype(float),
        "day_offset": (day_number[q] - day_number[p]).astype(float),
        # --- S1: weather observed up to t-1h -------------------------------------------------------
        "temp_last": temp[p - 1],
        "temp_mean24": _window_mean(tcs, p, 24),
        "temp_trend24": temp[p - 1] - temp[p - 25],
        "hum_last": hum[p - 1],
        # --- S2 (oracle, NOT deployable): weather observed at the target hour ----------------------
        "temp_T": temp[q],
        "hum_T": hum[q],
    }
    table = pd.DataFrame({c: np.asarray(v, dtype=np.float64) for c, v in feats.items()})
    table.insert(0, "scale", table["mean_168"].to_numpy())
    table.insert(0, "y", y[q])
    table.insert(0, "target_pos", q)
    table.insert(0, "target_time", idx[q])
    table.insert(0, "issue_pos", p)
    table.insert(0, "issue_time", idx[p])
    table.insert(0, "zone", zone)
    return table.reset_index(drop=True)


def truncated_copy(hourly: pd.DataFrame, issue_pos: int) -> pd.DataFrame:
    """Copy of ``hourly`` in which every *observed* quantity from position ``issue_pos`` on is NaN.

    Calendar columns are kept (they are known in advance). Used by the truncation leakage test: features
    built from this copy must equal those built from the full frame.
    """
    out = hourly.copy()
    obs = [c for c in out.columns if c in ("zone_1", "zone_2", "zone_3", "temperature", "humidity", "wind_speed",
                                           "general_diffuse_flow", "diffuse_flow")]
    out.iloc[issue_pos:, [out.columns.get_loc(c) for c in obs]] = np.nan
    return out
