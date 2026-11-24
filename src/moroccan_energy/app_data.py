"""Data access for the Streamlit dashboard (no Streamlit import: everything here is plain pandas and unit-tested).

The dashboard only *replays* stored Phase 2 / Phase 3A outputs of the 2017 Tetouan backtest. It never trains a model,
downloads weights, needs a GPU, or produces a forecast for a date that is not in the stored backtest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import load_forecasts, load_intervals, period_of
from .preprocessing import load_processed

from .config import PERIODS, ZONES as _ZONES

ZONES = list(_ZONES)
ZONE_LABELS = {"zone_1": "Zone 1", "zone_2": "Zone 2", "zone_3": "Zone 3"}
PERIOD_LABELS = {"warmup": "Warm-up (development)", "val": "Validation (tuning & selection)", "test": "Test (frozen holdout)"}
PERIOD_RANGES = PERIODS  # single source: config.py (M5)
UNIT_NOTE = "kW (assumed - the source does not state units)"
DATA_COVERAGE = "1 Jan - 30 Dec 2017 (364 days, hourly after aggregation), three distribution zones of Tetouan, Morocco"
BEYOND_DATA_NOTE = ("One forecast issued at 00:00 on 31 Dec 2017, the hour after the dataset ends. It covers 31 Dec 2017 - 1 Jan 2018, for which "
                    "NO observation exists, so it has NOT been evaluated. It is still a 2017/2018 date: it says nothing about 2026 or about Morocco as a whole.")
NOT_LIVE_NOTE = ("Historical replay of a 2017 backtest. These are NOT live forecasts and say nothing about electricity "
                 "consumption in 2026 or about Morocco as a whole.")


@dataclass
class AppData:
    root: Path
    hourly: pd.DataFrame
    forecasts: pd.DataFrame
    intervals: pd.DataFrame
    selection: dict
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    beyond: pd.DataFrame = field(default_factory=pd.DataFrame)  # M8: the one NOT-evaluated forecast, kept apart from `forecasts`

    @property
    def primary(self) -> dict[str, str]:
        return {"baseline": self.selection["best_baseline"], "lightgbm": self.selection["lgbm_primary"], "chronos": self.selection["chronos_primary"]}

    def model_labels(self) -> dict[str, str]:
        p = self.primary
        return {
            p["chronos"]: "Chronos-2 (provisional champion)",
            p["lightgbm"]: "LightGBM",
            p["baseline"]: "Seasonal naive (selected baseline)",
            "snaive_24": "Seasonal naive, same hour yesterday",
            "snaive_168": "Seasonal naive, same hour last week",
        }

    def table(self, name: str) -> pd.DataFrame:
        """A Phase 3A table (CSV in reports/phase3a/tables); an empty frame if it has not been generated."""
        return self.tables.get(name, pd.DataFrame())


def load_app_data(root: Path | str) -> AppData:
    root = Path(root)
    hourly = load_processed(root / "data" / "processed" / "tetouan_hourly.csv")
    selection = json.loads((root / "reports" / "phase2" / "selection.json").read_text(encoding="utf-8"))
    tdir = root / "reports" / "phase3a" / "tables"
    tables = {}
    if tdir.exists():
        for f in sorted(tdir.glob("*.csv")):
            tables[f.stem] = pd.read_csv(f)
    for sub in ("m4", "m7"):  # later milestones: tables are prefixed with the milestone name, e.g. "m7_lgbm_shap_by_family"
        d = root / "reports" / sub
        if d.exists():
            for f in sorted(d.glob("*.csv")):
                tables[f"{sub}_{f.stem}"] = pd.read_csv(f)
    bfile = root / "reports" / "m8" / "beyond_data_forecast.csv"
    beyond = pd.read_csv(bfile, parse_dates=["issue_time", "target_time"]) if bfile.exists() else pd.DataFrame()
    return AppData(root=root, hourly=hourly, forecasts=load_forecasts(root), intervals=load_intervals(root), selection=selection, tables=tables,
                   beyond=beyond)


# --------------------------------------------------------------------------- #
# Views onto the stored forecasts
# --------------------------------------------------------------------------- #
def issue_days(data: AppData, period: str) -> pd.DatetimeIndex:
    a, b = PERIOD_RANGES[period]
    avail = pd.DatetimeIndex(sorted(data.forecasts["issue_time"].unique()))
    return avail[(avail >= a) & (avail <= pd.Timestamp(b))]


def forecast_slice(data: AppData, zone: str, issue_time: pd.Timestamp, models: list[str]) -> pd.DataFrame:
    """Wide table: step, target_time, actual and one column per model (point forecasts of ONE stored forecast)."""
    d = data.forecasts[(data.forecasts["zone"] == zone) & (data.forecasts["issue_time"] == issue_time) & data.forecasts["model"].isin(models)]
    if d.empty:
        return pd.DataFrame(columns=["h", "target_time", "actual", *models])
    wide = d.pivot_table(index=["h", "target_time"], columns="model", values="y_pred").reset_index()
    actual = d.drop_duplicates("h").set_index("h")["y_true"]
    wide.insert(2, "actual", wide["h"].map(actual))
    return wide[["h", "target_time", "actual", *[m for m in models if m in wide.columns]]]


def interval_slice(data: AppData, zone: str, issue_time: pd.Timestamp, variant: str) -> pd.DataFrame:
    """Stored 80 % / 95 % interval of one forecast variant (e.g. 'chronos2_C1_ctx8192__conformal'); empty if not available."""
    d = data.intervals[(data.intervals["zone"] == zone) & (data.intervals["issue_time"] == issue_time) & (data.intervals["model"] == variant)]
    return d.sort_values("h")[["h", "target_time", "y_pred", "lo_80", "hi_80", "lo_95", "hi_95"]].reset_index(drop=True)


def interval_variants(data: AppData) -> list[str]:
    return sorted(data.intervals["model"].unique())


def history_before(data: AppData, zone: str, issue_time: pd.Timestamp, hours: int = 72) -> pd.Series:
    """The ``hours`` hourly observations that were already known at the issue time (strictly before it)."""
    s = data.hourly[zone]
    return s.loc[issue_time - pd.Timedelta(hours=hours): issue_time - pd.Timedelta("1h")]


def threshold_for(data: AppData, zone: str, issue_time: pd.Timestamp, policy: str) -> float:
    t = data.table("peak_thresholds")
    if t.empty:
        return float("nan")
    t = t.assign(issue_time=pd.to_datetime(t["issue_time"]))
    r = t[(t["zone"] == zone) & (t["issue_time"] == issue_time) & (t["policy"] == policy)]
    return float(r["threshold"].iloc[0]) if len(r) else float("nan")


def metrics_for_forecast(fs: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """MAE, WAPE and peak error of the displayed forecast (one issue day, 48 steps) for each model."""
    rows = []
    for m in models:
        if m not in fs.columns:
            continue
        e = fs[m] - fs["actual"]
        d1 = fs["h"] <= 24
        rows.append({"model": m, "MAE": float(e.abs().mean()), "WAPE %": float(100 * e.abs().sum() / fs["actual"].abs().sum()),
                     "peak error day 1 (%)": float(100 * (fs.loc[d1, m].max() - fs.loc[d1, "actual"].max()) / fs.loc[d1, "actual"].max()),
                     "peak hour day 1 (forecast)": int(pd.to_datetime(fs.loc[d1].loc[fs.loc[d1, m].idxmax(), "target_time"]).hour),
                     "peak hour day 1 (actual)": int(pd.to_datetime(fs.loc[d1].loc[fs.loc[d1, "actual"].idxmax(), "target_time"]).hour)})
    return pd.DataFrame(rows)


def fmt_pct(x: float, digits: int = 2) -> str:
    """Format a percentage; NaN is shown as 'n/a' (unavailable), never as 0."""
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def period_of_issue(issue_time: pd.Timestamp) -> str:
    return str(period_of(pd.Series([issue_time])).iloc[0])


def alert_frame(data: AppData, zone: str, issue_time: pd.Timestamp, variant: str, policy: str) -> pd.DataFrame:
    """Hourly alert levels of one stored forecast: interval slice + observed outcome + causal threshold + level."""
    from .peak_decision import alert_level

    iv = data.intervals[(data.intervals["zone"] == zone) & (data.intervals["issue_time"] == issue_time) & (data.intervals["model"] == variant)].sort_values("h")
    if iv.empty:
        return pd.DataFrame()
    out = iv[["h", "target_time", "y_true", "y_pred", "lo_80", "hi_80"]].copy()
    thr = threshold_for(data, zone, issue_time, policy)
    out["threshold"] = thr
    out["level"] = alert_level(out["lo_80"], out["hi_80"], out["threshold"])
    out["event"] = out["y_true"] >= out["threshold"] if np.isfinite(thr) else np.nan
    return out


def zone_descriptives(hourly: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics per zone for the overview page (assumed kW)."""
    rows = []
    for z in ZONES:
        s = hourly[z]
        prof = s.groupby(s.index.hour).mean()
        rows.append({"zone": ZONE_LABELS[z], "mean": s.mean(), "median": s.median(), "std": s.std(), "min": s.min(), "max": s.max(), "peak / mean": s.max() / s.mean(),
                     "load factor (mean/max)": s.mean() / s.max(), "mean-profile peak hour": int(prof.idxmax()), "mean-profile trough hour": int(prof.idxmin())})
    return pd.DataFrame(rows)


def period_point_metrics(data: AppData, period: str, models: list[str]) -> pd.DataFrame:
    """MAE, RMSE, WAPE and bias per (zone, model) from the stored forecasts of one period."""
    from .metrics import point_metrics

    d = data.forecasts[(data.forecasts["period"] == period) & data.forecasts["model"].isin(models)]
    return point_metrics(d, ["zone", "model"]).reset_index()
