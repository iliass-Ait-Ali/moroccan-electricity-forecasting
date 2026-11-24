"""Audit-only access to the public Moroccan smart-meter dataset (M10). Nothing here models or forecasts these data.

Dataset: *High-Resolution Load Dataset from Smart Meters Across Various Cities in Morocco* (Bensalah, M., 2025),
Zenodo record 16423697, DOI 10.5281/zenodo.16423697, licence CC BY 4.0 (attribution required). Four CSV files:
Laayoune, Boujdour and Foum Eloued at 10-minute resolution, values in **amperes** (per the record description), and
Marrakech at 30-minute resolution, values in **kilowatts**.

The raw files are git-ignored under ``data/external/smart_meter_morocco/``; :func:`download` fetches them and refuses
any file whose MD5 (published by Zenodo) or SHA-256 (recorded on first download, 2026-11-24) differs.

What the audit looks for (all reported, nothing silently repaired):

* file format: separator, decimal mark, timestamp format, line endings (the Marrakech file uses bare CR line endings);
* the time grid: duplicates, missing steps, off-grid stamps, backward jumps, and +-1 h jumps that look like clock changes;
* the Marrakech midnight convention: ``00:00`` rows carry the date of the *previous* day (they follow ``23:30`` of that
  same date); :func:`redate_midnight` shows what the corrected stamp would be;
* values: missing, non-numeric, negative, zeros, runs of zeros and of repeated identical values (flatlines);
* clock behaviour: the shift of the mean daily load profile across each detected clock change, versus control dates.
"""

from __future__ import annotations

import hashlib
import io
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR

ZENODO_RECORD = 16423697
DOI = "10.5281/zenodo.16423697"
LICENCE = "CC BY 4.0"
CITATION = ("Bensalah, M. (2025). High-Resolution Load Dataset from Smart Meters Across Various Cities in Morocco. "
            "Zenodo. https://doi.org/10.5281/zenodo.16423697")
RAW_DIR = DATA_DIR / "external" / "smart_meter_morocco"


@dataclass(frozen=True)
class MeterFile:
    city: str
    name: str
    step_min: int
    unit: str
    md5: str
    sha256: str
    size: int
    decimal: str
    ts_format: str


FILES: dict[str, MeterFile] = {
    "Laayoune": MeterFile("Laayoune", "Laayoune 10T.csv", 10, "A", "1bd3c0747eeff48905930a9dc25dff1d",
                          "1af411221a286e88a3a60e326428e560d692ff7d2e2e6bce495238194035517a", 4465657, ",", "%d/%m/%Y %H:%M"),
    "Boujdour": MeterFile("Boujdour", "Boujdour 10T.csv", 10, "A", "cb5a910f6061ba6dcff786cdeb797d2f",
                          "4f3f72ff304cdbd34d0a1c69a920812f8f4451c420603d4f06854bdfd6f7cb4f", 3211779, ",", "%d/%m/%Y %H:%M"),
    "Foum Eloued": MeterFile("Foum Eloued", "Foum Eloued 10T.csv", 10, "A", "12625fc80a56294f93ba3b9172e553c0",
                             "912b8db7ef7d54e1297b9ac773154cb35cd0303868803ce4e600ee0a6db3a1d6", 5414259, ",", "%d/%m/%Y %H:%M"),
    "Marrakech": MeterFile("Marrakech", "Marrakech 30T.csv", 30, "kW", "2d1cd7ff25586204b290879abf00251d",
                           "934846030fc2788afdf366ff75ec90efb54e14a10bd1519f3e1f2f123a1e4f32", 488016, ".", "%Y-%m-%d %H:%M:%S"),
}


# --------------------------------------------------------------------------- #
# Download and loading
# --------------------------------------------------------------------------- #
def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, spec: MeterFile) -> None:
    md5, sha = _digest(path, "md5"), _digest(path, "sha256")
    if md5 != spec.md5 or sha != spec.sha256:
        raise ValueError(f"{path.name}: checksum mismatch (md5 {md5}, sha256 {sha}); the upstream file changed or the download is corrupt")


def download(dest: Path = RAW_DIR, force: bool = False) -> list[Path]:
    """Fetch the four files from Zenodo into ``dest`` and verify both checksums."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for spec in FILES.values():
        path = dest / spec.name
        if force or not path.exists():
            url = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{urllib.parse.quote(spec.name)}/content"
            req = urllib.request.Request(url, headers={"User-Agent": "moroccan-energy-audit"})
            with urllib.request.urlopen(req, timeout=120) as r:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.read())
            verify(tmp, spec)
            tmp.replace(path)
        verify(path, spec)
        out.append(path)
    return out


def read_raw(path: Path, spec: MeterFile) -> pd.DataFrame:
    """Read one file exactly as published: string timestamps parsed with the file's format, values as float, row order kept.

    Line endings are normalised first (the Marrakech file uses bare CR). The result has a column ``timestamp`` (not an index,
    because the published order is not monotonic and contains duplicates) and one float column per zone.
    """
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    df = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    ts = pd.to_datetime(df.pop("DateTime"), format=spec.ts_format, errors="coerce")
    if ts.isna().any():
        raise ValueError(f"{path.name}: {int(ts.isna().sum())} timestamps do not match {spec.ts_format!r}")
    vals = df.apply(lambda c: pd.to_numeric(c.str.replace(",", ".", regex=False) if spec.decimal == "," else c, errors="coerce"))
    vals.insert(0, "timestamp", ts)
    vals.attrs["non_numeric"] = {c: int((vals[c].isna() & df[c].notna()).sum()) for c in df.columns}
    return vals


# --------------------------------------------------------------------------- #
# Audit helpers (pure functions, unit-tested on synthetic data)
# --------------------------------------------------------------------------- #
def jumps(ts: pd.Series, step_min: int) -> pd.DataFrame:
    """Every place where consecutive published stamps are not exactly one step apart.

    A jump of exactly one hour (plus or minus one step) is labelled a *clock change* only when it lands on 02:00 (falling back)
    or 03:00 (springing forward), the hours at which Moroccan and European clocks change; otherwise it is a gap or a backward jump.
    """
    d = ts.diff()
    step = pd.Timedelta(minutes=step_min)
    idx = d.index[(d != step) & d.notna()]
    rows = []
    for i in idx:
        pos = ts.index.get_loc(i)
        delta = d.loc[i]
        to = ts.iloc[pos]
        if delta == pd.Timedelta(minutes=step_min) - pd.Timedelta(hours=1) and to.hour == 2 and to.minute == 0:
            kind = "clock back 1 h"
        elif delta == pd.Timedelta(minutes=step_min) + pd.Timedelta(hours=1) and to.hour == 3 and to.minute == 0:
            kind = "clock forward 1 h"
        elif delta == pd.Timedelta(0):
            kind = "repeated stamp"
        elif delta < pd.Timedelta(0):
            kind = "backward jump"
        elif delta % step != pd.Timedelta(0):
            kind = "off-grid step"
        else:
            kind = f"gap of {int(delta / step) - 1} step(s)"
        rows.append({"row": int(pos), "from": ts.iloc[pos - 1], "to": ts.iloc[pos], "delta_min": delta / pd.Timedelta(minutes=1), "kind": kind})
    return pd.DataFrame(rows, columns=["row", "from", "to", "delta_min", "kind"])


def redate_midnight(ts: pd.Series) -> tuple[pd.Series, int]:
    """Move a ``00:00`` stamp to the next day when it directly follows a stamp later on the *same* date.

    Returns the corrected series and the number of stamps changed. Used only to *describe* the Marrakech convention.
    """
    t = ts.copy()
    prev = t.shift(1)
    m = (t.dt.hour == 0) & (t.dt.minute == 0) & prev.notna() & (prev.dt.normalize() == t.dt.normalize()) & (prev > t)
    t[m] = t[m] + pd.Timedelta(days=1)
    return t, int(m.sum())


def grid_summary(ts: pd.Series, step_min: int) -> dict:
    """Duplicates, missing grid points and off-grid stamps of a (possibly unordered) series of stamps."""
    u = pd.DatetimeIndex(ts.drop_duplicates()).sort_values()
    on_grid = (u - u[0]) % pd.Timedelta(minutes=step_min) == pd.Timedelta(0)
    grid = pd.date_range(u[0], u[-1], freq=f"{step_min}min")
    return {"rows": int(len(ts)), "first": u[0], "last": u[-1], "days": round((u[-1] - u[0]) / pd.Timedelta(days=1), 2),
            "duplicate_stamps": int(ts.duplicated().sum()), "expected_grid_points": int(len(grid)),
            "missing_grid_points": int(len(grid.difference(u))), "off_grid_stamps": int((~on_grid).sum()),
            "monotonic_as_published": bool(ts.is_monotonic_increasing)}


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """Lengths of the runs of True in a boolean array."""
    m = np.r_[False, np.asarray(mask, dtype=bool), False]
    edges = np.flatnonzero(np.diff(m.astype(int)))
    return edges[1::2] - edges[::2]


def value_summary(df: pd.DataFrame, step_min: int, flat_min_steps: int = 6) -> pd.DataFrame:
    """Per zone: count, NaN, negative, zeros, longest zero run, flatline runs (>= ``flat_min_steps`` identical non-zero values)."""
    rows = []
    for c in [c for c in df.columns if c != "timestamp"]:
        v = df[c].to_numpy(dtype=float)
        zero = v == 0
        zr = run_lengths(zero)
        same = np.r_[False, (np.diff(v) == 0) & (v[1:] != 0)]
        fr = run_lengths(same) + 1
        fr = fr[fr >= flat_min_steps]
        rows.append({"zone": c, "n": int(len(v)), "nan": int(np.isnan(v).sum()), "negative": int((v < 0).sum()), "zeros": int(zero.sum()),
                     "zero_pct": round(100 * zero.mean(), 3), "zero_runs": int(len(zr)), "longest_zero_run_h": round(float(zr.max(initial=0)) * step_min / 60, 2),
                     "flatline_runs": int(len(fr)), "longest_flatline_h": round(float(fr.max(initial=0)) * step_min / 60, 2),
                     "mean": float(np.nanmean(v)), "p50": float(np.nanmedian(v)), "p99": float(np.nanpercentile(v, 99)), "max": float(np.nanmax(v))})
    return pd.DataFrame(rows)


def profile_shift(ts: pd.Series, load: pd.Series, event: pd.Timestamp, days: int = 14, max_lag_min: int = 120, step_min: int = 10) -> dict:
    """Lag (minutes) that best aligns the mean daily profile of the ``days`` after ``event`` with the ``days`` before.

    Negative = the same behaviour is stamped *earlier* on the file clock after the event (what a clock falling back while
    people keep the same civil time would produce). One day on each side of the event is excluded; zeros are ignored.
    """
    s = pd.Series(load.to_numpy(dtype=float), index=pd.DatetimeIndex(ts))
    s = s[~s.index.duplicated()]
    s = s[s > 0]
    e = pd.Timestamp(event)
    ix = s.index

    def prof(x: pd.Series) -> pd.Series:
        p = x.groupby(x.index.hour * 60 + x.index.minute).mean()
        return (p - p.mean()) / p.std()

    before = prof(s[(ix >= e - pd.Timedelta(days=days)) & (ix < e - pd.Timedelta(days=1))])
    after = prof(s[(ix >= e + pd.Timedelta(days=1)) & (ix < e + pd.Timedelta(days=days))])
    common = before.index.intersection(after.index)
    before, after = before.loc[common].to_numpy(), after.loc[common].to_numpy()
    k_max = max_lag_min // step_min
    lags = list(range(-k_max, k_max + 1))
    corr = [float(np.corrcoef(np.roll(after, -k), before)[0, 1]) for k in lags]
    best = int(np.argmax(corr))
    return {"event": e, "shift_min": lags[best] * step_min, "corr_at_best": corr[best], "corr_at_zero": corr[lags.index(0)]}


def all_zero_runs(df: pd.DataFrame, step_min: int, min_hours: float = 1.0) -> pd.DataFrame:
    """Runs of consecutive published rows in which EVERY zone is exactly 0, lasting at least ``min_hours``.

    Exact zeros in all feeders at once (and, below, in several cities at once) are far more likely an acquisition outage
    written as 0 than zero demand; such rows should be treated as missing, never as observed load.
    """
    z = (df.drop(columns="timestamp") == 0).all(axis=1).to_numpy()
    m = np.r_[False, z, False]
    edges = np.flatnonzero(np.diff(m.astype(int)))
    rows = []
    for a, b in zip(edges[::2], edges[1::2]):
        hours = (b - a) * step_min / 60
        if hours >= min_hours:
            rows.append({"start": df["timestamp"].iloc[a], "end": df["timestamp"].iloc[b - 1], "rows": int(b - a), "hours": round(hours, 2)})
    return pd.DataFrame(rows, columns=["start", "end", "rows", "hours"])
