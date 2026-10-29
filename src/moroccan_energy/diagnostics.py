"""Descriptive error diagnostics for the stored forecasts (Phase 3A, Task B).

Everything here *describes* errors that already exist in the stored forecasts. Nothing trains, tunes or selects a
model, and no number computed here may be used to change a Phase 2 decision: the November-December block has been
inspected, so conclusions drawn from it are hypotheses, not validated findings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import build_feature_table

# Episodes identified in the Phase 1 EDA (daily-level data, before any forecasting) and used here only as labels.
TEST_EPISODES = {
    "1-9 Nov (before the Zone 3 irregular period)": ("2017-11-01", "2017-11-09"),
    "10-21 Nov (Zone 3 irregular daytime level, Phase 1 section 10.4)": ("2017-11-10", "2017-11-21"),
    "22 Nov-30 Dec (after)": ("2017-11-22", "2017-12-30"),
}


def episode_of(dates: pd.Series) -> pd.Series:
    out = pd.Series("outside test block", index=dates.index, dtype=object)
    for name, (a, b) in TEST_EPISODES.items():
        out[(dates >= a) & (dates <= pd.Timestamp(b) + pd.Timedelta("23h"))] = name
    return out


# --------------------------------------------------------------------------- #
# Level vs shape
# --------------------------------------------------------------------------- #
def forecast_day_errors(fc: pd.DataFrame) -> pd.DataFrame:
    """Per (zone, model, issue, forecast day 1/2): daily level error and within-day shape error.

    * ``level_err`` = mean(forecast) - mean(actual) over the 24 hours (kW);
    * ``shape_rmse`` = RMS of the hourly errors after removing each day's own mean error, i.e. the error in *how the
      day is distributed over the hours* given the right level;
    * ``sse_level_share`` = share of the day's squared error that is due to the level error (24 * level_err^2 / SSE).
    """
    d = fc.copy()
    d["day"] = (d["h"] - 1) // 24 + 1
    d["err"] = d["y_pred"] - d["y_true"]
    keys = ["zone", "model", "issue_time", "day"]
    g = d.groupby(keys)
    out = pd.DataFrame({
        "n_hours": g.size(), "actual_mean": g["y_true"].mean(), "forecast_mean": g["y_pred"].mean(),
        "level_err": g["err"].mean(), "abs_err_sum": g["err"].apply(lambda e: e.abs().sum()),
        "sse": g["err"].apply(lambda e: float((e**2).sum())),
    })
    out["shape_rmse"] = g["err"].apply(lambda e: float(np.sqrt(((e - e.mean()) ** 2).mean())))
    out["level_err_pct"] = 100 * out["level_err"] / out["actual_mean"]
    out["sse_level_share"] = 24 * out["level_err"] ** 2 / out["sse"]
    out["target_date"] = out.index.get_level_values("issue_time") + pd.to_timedelta((out.index.get_level_values("day") - 1) * 24, unit="h")
    return out.reset_index()


def level_shape_summary(day_err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Aggregate level/shape errors; the 'level share' is the pooled share of squared error explained by day-level bias."""
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n_forecast_days": len(g), "mean_abs_level_err_pct": g["level_err_pct"].abs().mean(), "mean_level_err_pct": g["level_err_pct"].mean(),
            "mean_shape_rmse": g["shape_rmse"].mean(), "level_share_of_squared_error_%": 100 * (24 * g["level_err"] ** 2).sum() / g["sse"].sum(),
        })
    return day_err.groupby(by, observed=True).apply(agg, include_groups=False)


# --------------------------------------------------------------------------- #
# Observable-at-issue regime descriptors
# --------------------------------------------------------------------------- #
def issue_context(hourly: pd.DataFrame, zone: str, issues: pd.DatetimeIndex) -> pd.DataFrame:
    """What a model could see at each issue time about the recent level of ``zone`` (all computed from data before the issue).

    ``level_ratio`` = mean of the last 24 h / mean of the last 168 h; ``recent_shift_pct`` = largest absolute
    day-to-day change (in %) among the daily means of the 7 days before the issue.
    """
    pos = [hourly.index.get_loc(t) for t in issues]
    tab = build_feature_table(hourly, zone, issue_positions=pos)
    ctx = tab[tab["h"] == 1][["issue_time", "mean_24", "mean_168", "std_24", "last_obs"]].copy()
    ctx["level_ratio"] = ctx["mean_24"] / ctx["mean_168"]
    s = hourly[zone]
    rows = []
    for t in ctx["issue_time"]:
        w = s.loc[t - pd.Timedelta(days=7): t - pd.Timedelta("1h")]
        dm = w.groupby(w.index.normalize()).mean()
        rows.append(float((dm.pct_change().abs() * 100).max()))
    ctx["recent_shift_pct"] = rows
    ctx["zone"] = zone
    return ctx


def bin_values(x: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    """Fixed-edge bins (edges must be chosen WITHOUT looking at the evaluated block)."""
    return pd.cut(x, bins=[-np.inf, *edges, np.inf], labels=labels)


LEVEL_RATIO_EDGES = ([0.95, 1.05], ["last day >5 % below the last week", "within +-5 %", "last day >5 % above the last week"])
SHIFT_EDGES = ([5.0, 10.0], ["calm (<5 % day-to-day)", "moderate (5-10 %)", "turbulent (>10 %)"])


def weather_bins_from_training(hourly: pd.DataFrame, train_end: str = "2017-08-31 23:00", n_bins: int = 4) -> dict[str, np.ndarray]:
    """Quantile edges of temperature / humidity / solar computed on the TRAINING period only (Jan-Aug)."""
    tr = hourly.loc[:train_end]
    q = np.linspace(0, 1, n_bins + 1)[1:-1]
    return {c: tr[c].quantile(q).to_numpy() for c in ("temperature", "humidity", "general_diffuse_flow")}


def attach_weather(fc: pd.DataFrame, hourly: pd.DataFrame, edges: dict[str, np.ndarray]) -> pd.DataFrame:
    """Attach the weather observed AT THE TARGET HOUR and its bin (diagnostic only: this is not available at issue time)."""
    out = fc.copy()
    w = hourly[["temperature", "humidity", "general_diffuse_flow"]].reindex(out["target_time"]).reset_index(drop=True)
    for c in w.columns:
        out[c] = w[c].to_numpy()
        e = list(edges[c])
        out[f"{c}_bin"] = pd.cut(out[c], bins=[-np.inf, *e, np.inf], labels=[f"Q{i + 1}" for i in range(len(e) + 1)])
    return out


def wape_bias_by(fc: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """WAPE (%), bias (% of mean load) and row count for each group."""
    def agg(g: pd.DataFrame) -> pd.Series:
        y, f = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        return pd.Series({"n": len(g), "WAPE_%": 100 * np.abs(y - f).sum() / np.abs(y).sum(), "bias_%": 100 * (f - y).mean() / y.mean()})
    return fc.groupby(by, observed=True).apply(agg, include_groups=False)


# --------------------------------------------------------------------------- #
# Co-movement of zones (is a Zone 3 level change mirrored elsewhere?)
# --------------------------------------------------------------------------- #
def daily_zone_means(hourly: pd.DataFrame, zones: list[str]) -> pd.DataFrame:
    d = hourly[zones].resample("D").mean()
    d["total"] = d[zones].sum(axis=1)
    return d


def zone_transfer_check(daily: pd.DataFrame, zone: str, a: str, b: str, ref_days: int = 7) -> pd.DataFrame:
    """Compare ``zone``'s daily mean in the window [a, b] with the mean of the ``ref_days`` days before ``a``, for every zone and the total.

    If ``zone``'s change were mirrored by the other zones the *total* would move much less than ``zone`` itself.
    Descriptive only: it cannot establish load transfer.
    """
    a_ts, b_ts = pd.Timestamp(a), pd.Timestamp(b)
    ref = daily.loc[a_ts - pd.Timedelta(days=ref_days): a_ts - pd.Timedelta(days=1)].mean()
    win = daily.loc[a_ts:b_ts].mean()
    out = pd.DataFrame({"reference_mean": ref, "window_mean": win})
    out["change"] = out["window_mean"] - out["reference_mean"]
    out["change_%"] = 100 * out["change"] / out["reference_mean"]
    return out
