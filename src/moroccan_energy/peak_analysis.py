"""Peak-demand definitions and summaries for the three Tetouan distribution zones.

Peaks here are *zone-level, hourly-average* demand peaks inside this dataset. They are not
national Moroccan system peaks.

IMPORTANT: thresholds computed on the full year are in-sample descriptions of 2017. For
forecasting evaluation (Phase 2) a threshold must be estimated on the training period only.
"""

from __future__ import annotations

import pandas as pd

from .data_loader import ZONE_COLUMNS


def peak_thresholds(hourly: pd.DataFrame, quantile: float = 0.95, zones: list[str] | None = None) -> pd.Series:
    """Per-zone threshold = ``quantile`` of the hourly average demand (NaN hours ignored)."""
    zones = ZONE_COLUMNS if zones is None else zones
    return hourly[zones].quantile(quantile).rename(f"p{int(round(quantile * 100))}")


def flag_peak_hours(hourly: pd.DataFrame, thresholds: pd.Series) -> pd.DataFrame:
    """Boolean frame, True where the zone's hourly demand is >= its threshold."""
    return pd.DataFrame({z: hourly[z] >= thresholds[z] for z in thresholds.index}, index=hourly.index)


def annual_peaks(hourly: pd.DataFrame, zones: list[str] | None = None) -> pd.DataFrame:
    """Highest hourly-average demand per zone, its timestamp, and the intra-hour 10-min maximum."""
    zones = ZONE_COLUMNS if zones is None else zones
    rows = []
    for z in zones:
        ts = hourly[z].idxmax()
        rows.append(
            {
                "zone": z,
                "peak_hourly_avg_kw": hourly.at[ts, z],
                "timestamp": ts,
                "max_10min_in_that_hour_kw": hourly.at[ts, f"{z}_max_10min"] if f"{z}_max_10min" in hourly else float("nan"),
                "ratio_to_annual_mean": hourly.at[ts, z] / hourly[z].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("zone")


def daily_peaks(hourly: pd.DataFrame, zones: list[str] | None = None) -> pd.DataFrame:
    """For every calendar day and zone: the day's peak value and the hour (0-23) at which it occurs.

    Days whose peak hour is missing are dropped. Columns are a MultiIndex ``(zone, {'peak', 'hour'})``.
    """
    zones = ZONE_COLUMNS if zones is None else zones
    day = hourly.index.normalize()
    out = {}
    for z in zones:
        s = hourly[z]
        g = s.groupby(day)
        peak = g.max()
        hour = g.idxmax().dropna().map(lambda t: t.hour)
        out[(z, "peak")] = peak
        out[(z, "hour")] = hour
    return pd.DataFrame(out).dropna()


def peak_events(flags: pd.Series) -> pd.DataFrame:
    """Group consecutive True hours of one zone into events (start, end, duration in hours)."""
    f = flags.fillna(False).astype(bool)
    event_id = (f != f.shift()).cumsum()
    events = []
    for _, grp in f[f].groupby(event_id[f]):
        events.append({"start": grp.index[0], "end": grp.index[-1], "duration_h": len(grp)})
    return pd.DataFrame(events, columns=["start", "end", "duration_h"])
