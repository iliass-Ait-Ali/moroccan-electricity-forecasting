"""Validation helpers: schema, missing values, duplicates, time axis, ranges and outliers.

Every function here *reports*; none of them modifies or drops data. Decisions about what to do
with a problem (drop, fill, flag, keep) are taken in the notebook / in preprocessing and are
documented there.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .data_loader import NATIVE_FREQ, RAW_COLUMNS

logger = logging.getLogger(__name__)

# Physically plausible bounds used only as a sanity screen (not as "truth").
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "temperature": (-15.0, 50.0),  # °C, northern Morocco
    "humidity": (0.0, 100.0),  # % relative humidity
    "wind_speed": (0.0, 40.0),  # m/s
    "general_diffuse_flow": (0.0, 1500.0),  # W/m² (assumed unit)
    "diffuse_flow": (0.0, 1500.0),  # W/m² (assumed unit)
    "zone_1": (0.0, np.inf),
    "zone_2": (0.0, np.inf),
    "zone_3": (0.0, np.inf),
}


# --------------------------------------------------------------------------- #
# Schema, missing values, duplicates
# --------------------------------------------------------------------------- #
def check_schema(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the clean column set / index type is not what the pipeline expects."""
    expected = [c for c in RAW_COLUMNS.values() if c != "timestamp"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index must be a DatetimeIndex")
    if df.index.tz is not None:
        raise ValueError("Index is time-zone aware; the dataset has no stated time zone and must stay naive")


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of NaN per column (infinite values are counted separately)."""
    out = pd.DataFrame(
        {
            "n_missing": df.isna().sum(),
            "pct_missing": df.isna().mean() * 100,
            "n_inf": np.isinf(df.select_dtypes("number")).sum().reindex(df.columns).fillna(0).astype(int),
        }
    )
    return out


def duplicate_summary(df: pd.DataFrame) -> dict[str, int]:
    """Duplicate timestamps, fully duplicated rows, and duplicated measurement rows ignoring time."""
    return {
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "duplicate_full_rows_including_time": int(df.reset_index().duplicated().sum()),
        "duplicate_measurement_rows_ignoring_time": int(df.duplicated().sum()),
    }


def check_physical_ranges(df: pd.DataFrame, ranges: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """Per-column count of values outside the plausible range, with observed min/max."""
    ranges = PLAUSIBLE_RANGES if ranges is None else ranges
    rows = []
    for col, (lo, hi) in ranges.items():
        if col not in df:
            continue
        s = df[col]
        rows.append(
            {
                "column": col,
                "observed_min": s.min(),
                "observed_max": s.max(),
                "allowed_min": lo,
                "allowed_max": hi,
                "n_out_of_range": int(((s < lo) | (s > hi)).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("column")


# --------------------------------------------------------------------------- #
# Time axis
# --------------------------------------------------------------------------- #
@dataclass
class TimestampReport:
    n_rows: int
    start: pd.Timestamp
    end: pd.Timestamp
    freq: str
    is_monotonic_increasing: bool
    n_duplicates: int
    n_expected: int
    n_missing: int
    step_counts: dict[str, int] = field(default_factory=dict)
    n_days: int = 0
    rows_per_day_counts: dict[int, int] = field(default_factory=dict)

    @property
    def is_regular(self) -> bool:
        """True iff sorted, unique and every step equals ``freq`` (no gaps, no repeats)."""
        return self.is_monotonic_increasing and self.n_duplicates == 0 and self.n_missing == 0 and len(self.step_counts) <= 1

    def as_series(self) -> pd.Series:
        return pd.Series(
            {
                "rows": self.n_rows,
                "start": self.start,
                "end": self.end,
                "expected_frequency": self.freq,
                "monotonic_increasing": self.is_monotonic_increasing,
                "duplicate_timestamps": self.n_duplicates,
                "expected_rows_for_complete_grid": self.n_expected,
                "missing_timestamps": self.n_missing,
                "distinct_step_sizes": self.step_counts,
                "calendar_days_present": self.n_days,
                "rows_per_day_histogram": self.rows_per_day_counts,
                "regular": self.is_regular,
            }
        )


def check_timestamps(index: pd.DatetimeIndex, freq: str = NATIVE_FREQ) -> TimestampReport:
    """Validate ordering, uniqueness and regularity of a time index against ``freq``."""
    if len(index) == 0:
        raise ValueError("Empty index")
    full = pd.date_range(index.min(), index.max(), freq=freq)
    steps = pd.Series(index).diff().dropna().value_counts()
    per_day = pd.Series(1, index=index).groupby(index.normalize()).sum().value_counts()
    return TimestampReport(
        n_rows=len(index),
        start=index.min(),
        end=index.max(),
        freq=freq,
        is_monotonic_increasing=bool(index.is_monotonic_increasing),
        n_duplicates=int(index.duplicated().sum()),
        n_expected=len(full),
        n_missing=len(full.difference(index)),
        step_counts={str(k): int(v) for k, v in steps.items()},
        n_days=int(index.normalize().nunique()),
        rows_per_day_counts={int(k): int(v) for k, v in per_day.items()},
    )


def find_missing_intervals(index: pd.DatetimeIndex, freq: str = NATIVE_FREQ) -> pd.DataFrame:
    """Contiguous runs of absent timestamps, as ``start, end, n_missing`` (empty frame if none)."""
    full = pd.date_range(index.min(), index.max(), freq=freq)
    absent = full.difference(index)
    if len(absent) == 0:
        return pd.DataFrame(columns=["start", "end", "n_missing"])
    step = pd.Timedelta(freq)
    run_id = (pd.Series(absent).diff() != step).cumsum().to_numpy()
    runs = pd.Series(absent).groupby(run_id).agg(["min", "max", "count"])
    return runs.rename(columns={"min": "start", "max": "end", "count": "n_missing"}).reset_index(drop=True)


def morocco_clock_changes(year: int, tz: str = "Africa/Casablanca") -> pd.DataFrame:
    """UTC-offset transitions for ``tz`` during ``year``, from the IANA tz database.

    Returned wall-clock times are the *local* times that are skipped (spring forward) or
    repeated (fall back) when the offset changes.
    """
    zone = ZoneInfo(tz)
    t = datetime(year, 1, 1, tzinfo=timezone.utc)
    stop = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    prev = t.astimezone(zone).utcoffset()
    rows = []
    while t < stop:
        t += timedelta(minutes=30)
        off = t.astimezone(zone).utcoffset()
        if off != prev:
            utc_naive = t.replace(tzinfo=None)  # transitions are on 30-min multiples, so t is the instant
            if off > prev:  # clocks jump forward: local interval [T+old, T+new) never exists
                lo, hi, kind = utc_naive + prev, utc_naive + off, "gap (local time skipped)"
            else:  # clocks fall back: local interval [T+new, T+old) happens twice
                lo, hi, kind = utc_naive + off, utc_naive + prev, "overlap (local time repeated)"
            rows.append(
                {
                    "utc_instant": pd.Timestamp(utc_naive),
                    "offset_before_h": prev.total_seconds() / 3600,
                    "offset_after_h": off.total_seconds() / 3600,
                    "affected_local_start": pd.Timestamp(lo),
                    "affected_local_end": pd.Timestamp(hi),
                    "artifact_if_civil_time": kind,
                }
            )
            prev = off
    return pd.DataFrame(rows)


def civil_time_artifact_check(index: pd.DatetimeIndex, year: int = 2017, tz: str = "Africa/Casablanca") -> pd.DataFrame:
    """Would a log written in *local civil time* show gaps/repeats at the clock changes?

    For each clock change, count the dataset timestamps that fall inside the affected local
    interval and compare with what a civil-time log would contain
    (0 in a skipped interval, 2 samples per slot in a repeated interval).
    """
    changes = morocco_clock_changes(year, tz)
    rows = []
    for _, r in changes.iterrows():
        n = int(((index >= r.affected_local_start) & (index < r.affected_local_end)).sum())
        slots = int((r.affected_local_end - r.affected_local_start) / pd.Timedelta(NATIVE_FREQ))
        expected_civil = 0 if r.artifact_if_civil_time.startswith("gap") else 2 * slots
        rows.append(
            {
                "affected_local_interval": f"{r.affected_local_start:%Y-%m-%d %H:%M} -> {r.affected_local_end:%H:%M}",
                "type": r.artifact_if_civil_time,
                "rows_in_dataset": n,
                "rows_expected_if_civil_time": expected_civil,
                "rows_expected_if_continuous_clock": slots,
                "consistent_with_civil_time": n == expected_civil,
            }
        )
    return pd.DataFrame(rows)


def _equation_of_time_minutes(day_of_year: np.ndarray | pd.Index) -> np.ndarray:
    """Spencer-type approximation of the equation of time in minutes (accurate to ~1-2 min)."""
    b = 2 * np.pi * (np.asarray(day_of_year) - 81) / 364
    return 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)


def estimate_clock_offset_from_solar(
    df: pd.DataFrame,
    longitude_deg: float = -5.37,
    column: str = "general_diffuse_flow",
    threshold: float = 20.0,
) -> pd.Series:
    """Estimate the daily offset (hours) between the dataset clock and UTC from the solar signal.

    For each day, take the midpoint between the first and the last interval where ``column``
    exceeds ``threshold``. That midpoint approximates *solar noon* in the dataset clock. Theoretical
    solar noon in UTC is ``12 - longitude/15 - EoT/60``. The difference is the clock's offset from
    UTC, which should be 0 in Morocco's winter civil time, +1 h in DST, or a constant if the log
    uses a fixed offset. It is a noisy estimate (cloud cover, threshold) good to ~0.1-0.2 h.
    """
    bright = df.loc[df[column] > threshold, column]
    day = bright.index.normalize()
    first = bright.index.to_series().groupby(day).min()
    last = bright.index.to_series().groupby(day).max()
    hour = lambda s: s.dt.hour + s.dt.minute / 60  # noqa: E731
    observed_noon = (hour(first) + hour(last) + 10 / 60) / 2  # +10 min: the last interval covers 10 more minutes
    noon_utc = 12 - longitude_deg / 15 - _equation_of_time_minutes(observed_noon.index.dayofyear) / 60
    return (observed_noon - noon_utc).rename("clock_offset_from_utc_h")


def sunset_hour_utc(day_of_year: np.ndarray | pd.Index, latitude_deg: float = 35.57, longitude_deg: float = -5.37) -> np.ndarray:
    """Approximate sunset time (decimal hours, UTC) for a place and day of year.

    Uses the standard solar-declination approximation, the same equation of time as above, and the
    sunrise/sunset zenith angle of 90.833 degrees (refraction + solar radius). Accurate to a few
    minutes; defaults are Tetouan's approximate coordinates.
    """
    n = np.asarray(day_of_year, dtype=float)
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + n) / 365)
    lat = np.radians(latitude_deg)
    cos_h = (np.cos(np.radians(90.833)) - np.sin(lat) * np.sin(decl)) / (np.cos(lat) * np.cos(decl))
    half_day_h = np.degrees(np.arccos(np.clip(cos_h, -1, 1))) / 15
    solar_noon_utc = 12 - longitude_deg / 15 - _equation_of_time_minutes(n) / 60
    return solar_noon_utc + half_day_h


def evening_ramp_hour(day: pd.Series) -> float:
    """Clock time (decimal hours) at which one day's evening load ramp reaches half its height.

    ``day`` is a 10-minute series covering one calendar day. The ramp is measured from the
    13:00-16:00 plateau to the day's 17:00-23:00 maximum; the first time after 15:00 that the
    (3-point smoothed) load exceeds the halfway level is returned (NaN if it never does).
    """
    v = day.rolling(3, center=True, min_periods=1).mean()
    h = v.index.hour + v.index.minute / 60
    plateau = v[(h >= 13) & (h < 16)].mean()
    peak = v[(h >= 17) & (h <= 23)].max()
    level = plateau + 0.5 * (peak - plateau)
    seg = v[(h >= 15) & (h <= 23.5)]
    hit = seg.index[(seg >= level).to_numpy()]
    return float(hit[0].hour + hit[0].minute / 60) if len(hit) else float("nan")


# --------------------------------------------------------------------------- #
# Outliers (flagging only)
# --------------------------------------------------------------------------- #
def iqr_outlier_mask(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Tukey fences: True where ``s`` is outside [Q1 - k*IQR, Q3 + k*IQR]. A *global* rule that
    cannot distinguish a genuine seasonal peak from an error."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


def local_deviation(s: pd.Series, window: int = 7) -> pd.Series:
    """Relative deviation of each point from the centred rolling median of ``window`` samples.

    Robust to the daily cycle (the median of 7 consecutive 10-min points tracks the local level),
    so large values isolate short spikes/dips rather than genuine peaks.
    """
    med = s.rolling(window, center=True, min_periods=window // 2 + 1).median()
    return (s - med) / med


def local_outlier_mask(s: pd.Series, rel_threshold: float = 0.15, window: int = 7) -> pd.Series:
    """True where |local relative deviation| exceeds ``rel_threshold``."""
    return local_deviation(s, window).abs() > rel_threshold


def largest_steps(s: pd.Series, n: int = 5) -> pd.DataFrame:
    """The ``n`` largest absolute consecutive changes in a series."""
    d = s.diff()
    top = d.abs().nlargest(n).index
    return pd.DataFrame({"value": s.loc[top], "change_from_previous": d.loc[top]})


def build_quality_summary(df: pd.DataFrame, freq: str = NATIVE_FREQ) -> dict:
    """Machine-readable summary of the checks above (used by the notebook's data-quality report)."""
    check_schema(df)
    ts = check_timestamps(df.index, freq)
    rng = check_physical_ranges(df)
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "start": str(ts.start),
        "end": str(ts.end),
        "timestamps_regular": ts.is_regular,
        "missing_timestamps": ts.n_missing,
        "missing_values_total": int(df.isna().sum().sum()),
        **duplicate_summary(df),
        "values_out_of_plausible_range": int(rng["n_out_of_range"].sum()),
    }
