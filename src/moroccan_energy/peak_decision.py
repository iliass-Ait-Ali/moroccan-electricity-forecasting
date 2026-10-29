"""Peak decision intelligence: rolling thresholds, event detection and uncertainty-aware alert levels.

The policies are specified in ``reports/phase3a/peak_policy_preregistration.md`` (written before any alert metric
was computed). Every threshold used at an issue time ``t`` is computed ONLY from hourly observations with
timestamps strictly before ``t``.

Unavailable is not zero: precision, recall and F1 are returned as NaN when their denominator is empty, and a
zone-period is marked ``assessable = False`` when it has too few actual events to say anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_EVENT_HOURS = 20
MIN_EVENT_DAYS = 10
HOURS_PER_DAY = 24


@dataclass(frozen=True)
class ThresholdPolicy:
    """kind: 'expanding' (from the start of the data), 'rolling' (last ``window_days`` days);
    basis: 'hourly' (quantile of hourly values) or 'daily_max' (quantile of daily maxima)."""

    name: str
    kind: str
    basis: str
    quantile: float
    window_days: int | None
    min_fraction: float  # fraction of the expected number of observations required
    primary_for: str = ""

    def describe(self) -> str:
        win = "all data so far" if self.kind == "expanding" else f"last {self.window_days} days"
        unit = "hourly values" if self.basis == "hourly" else "daily maxima"
        return f"{int(round(self.quantile * 100))}th percentile of {unit}, {win}"


POLICIES: dict[str, ThresholdPolicy] = {
    "expanding_p95": ThresholdPolicy("expanding_p95", "expanding", "hourly", 0.95, None, 1.0),
    "rolling28_p95": ThresholdPolicy("rolling28_p95", "rolling", "hourly", 0.95, 28, 0.8, primary_for="hour-level high-load events"),
    "rolling7_p95": ThresholdPolicy("rolling7_p95", "rolling", "hourly", 0.95, 7, 0.8),
    "rolling28_dailymax_p80": ThresholdPolicy("rolling28_dailymax_p80", "rolling", "daily_max", 0.80, 28, 0.75, primary_for="peak-day alerts"),
}
HOURLY_POLICIES = [n for n, p in POLICIES.items() if p.basis == "hourly"]
DAILY_POLICIES = [n for n, p in POLICIES.items() if p.basis == "daily_max"]


# --------------------------------------------------------------------------- #
# Thresholds (strictly causal)
# --------------------------------------------------------------------------- #
def history_before(series: pd.Series, issue_time: pd.Timestamp) -> pd.Series:
    """Observations with timestamp strictly before ``issue_time`` (the bin ``issue_time - 1h`` is the latest)."""
    return series.loc[series.index < issue_time]


def threshold_at(series: pd.Series, issue_time: pd.Timestamp, policy: ThresholdPolicy) -> tuple[float, int]:
    """(threshold, number of observations used) for one issue time; NaN when the history is too short or too gappy."""
    hist = history_before(series, issue_time).dropna()
    if policy.kind == "rolling":
        hist = hist.loc[hist.index >= issue_time - pd.Timedelta(days=policy.window_days)]
        expected = policy.window_days * (HOURS_PER_DAY if policy.basis == "hourly" else 1)
    else:
        expected = 28 * HOURS_PER_DAY if policy.basis == "hourly" else 28
    if policy.basis == "daily_max":
        full_days = hist.groupby(hist.index.normalize()).filter(lambda g: len(g) == HOURS_PER_DAY)
        values = full_days.groupby(full_days.index.normalize()).max()
    else:
        values = hist
    n = len(values)
    if n < policy.min_fraction * expected or n == 0:
        return float("nan"), n
    return float(values.quantile(policy.quantile)), n


def threshold_table(hourly: pd.DataFrame, zones: list[str], issues: pd.DatetimeIndex, policies: dict[str, ThresholdPolicy] | None = None) -> pd.DataFrame:
    """Long table (zone, issue_time, policy, threshold, n_obs) of the causal thresholds at every issue time."""
    policies = POLICIES if policies is None else policies
    rows = []
    for z in zones:
        s = hourly[z]
        for t in issues:
            for name, pol in policies.items():
                thr, n = threshold_at(s, t, pol)
                rows.append({"zone": z, "issue_time": t, "policy": name, "threshold": thr, "n_obs": n})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Event detection
# --------------------------------------------------------------------------- #
def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def event_metrics_from_counts(tp: int, fp: int, fn: int, tn: int, min_events: int) -> dict:
    """Precision/recall/F1 with explicit unavailability (NaN), never 0 for an empty denominator."""
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = float("nan") if (np.isnan(precision) or np.isnan(recall)) else (0.0 if tp == 0 else 2 * precision * recall / (precision + recall))
    actual = tp + fn
    assessable = actual >= min_events
    if not assessable:  # too few real events to say anything: the scores are withheld, the counts stay visible
        precision, recall, f1 = float("nan"), float("nan"), float("nan")
    status = "ok" if assessable else "insufficient events"
    if assessable and (np.isnan(precision) or np.isnan(recall)):
        status = "precision undefined" if np.isnan(precision) else "recall undefined"
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "actual_events": actual, "predicted_events": tp + fp,
            "precision": precision, "recall": recall, "F1": f1, "assessable": assessable, "status": status}


def hour_event_table(fc: pd.DataFrame, thresholds: pd.DataFrame, policies: list[str] | None = None) -> pd.DataFrame:
    """Attach the causal threshold of each issue to every forecast row (rows without a threshold are kept with NaN)."""
    pol = HOURLY_POLICIES if policies is None else policies
    th = thresholds[thresholds["policy"].isin(pol)][["zone", "issue_time", "policy", "threshold"]]
    return fc.merge(th, on=["zone", "issue_time"], how="inner")


def hour_event_metrics(ev: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Hour-level detection of 'actual >= threshold' by 'forecast >= threshold'; rows without a threshold are excluded
    (and counted in ``rows_without_threshold``)."""
    rows = []
    for key, g in ev.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        ok = g.dropna(subset=["threshold"])
        a, p = ok["y_true"] >= ok["threshold"], ok["y_pred"] >= ok["threshold"]
        m = event_metrics_from_counts(int((a & p).sum()), int((~a & p).sum()), int((a & ~p).sum()), int((~a & ~p).sum()), MIN_EVENT_HOURS)
        rows.append({**dict(zip(by, key)), "hours_evaluated": len(ok), "rows_without_threshold": len(g) - len(ok), **m})
    return pd.DataFrame(rows)


def day_event_table(fc: pd.DataFrame, thresholds: pd.DataFrame, policy: str = "rolling28_dailymax_p80") -> pd.DataFrame:
    """Per (zone, model, issue, forecast day): actual and forecast daily maximum against the daily-maximum threshold."""
    d = fc.copy()
    d["day"] = (d["h"] - 1) // 24 + 1
    g = d.groupby(["zone", "model", "issue_time", "day"])
    out = g.agg(actual_max=("y_true", "max"), forecast_max=("y_pred", "max"), n_hours=("h", "size")).reset_index()
    if "period" in d.columns:
        out = out.merge(d.drop_duplicates("issue_time")[["issue_time", "period"]], on="issue_time", how="left")
    th = thresholds[thresholds["policy"] == policy][["zone", "issue_time", "threshold"]]
    return out.merge(th, on=["zone", "issue_time"], how="inner")


def day_event_metrics(ev: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in ev.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        ok = g[(g["n_hours"] == 24)].dropna(subset=["threshold"])
        a, p = ok["actual_max"] >= ok["threshold"], ok["forecast_max"] >= ok["threshold"]
        m = event_metrics_from_counts(int((a & p).sum()), int((~a & p).sum()), int((a & ~p).sum()), int((~a & ~p).sum()), MIN_EVENT_DAYS)
        rows.append({**dict(zip(by, key)), "days_evaluated": len(ok), **m})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Peak timing and magnitude (descriptive extension of Phase 2)
# --------------------------------------------------------------------------- #
def peak_table(fc: pd.DataFrame) -> pd.DataFrame:
    """Per (zone, model, issue, forecast day): peak magnitude error, hour error and *regret*.

    Regret = actual daily maximum minus the actual load at the hour the model chose as its peak hour, as a
    percentage of the actual maximum: how much load-level information is lost if an operator acts on the
    forecast peak hour. It is small when several hours are nearly tied (a flat evening plateau), where the
    *hour* of the maximum is nearly unidentifiable.
    """
    d = fc.copy()
    d["day"] = (d["h"] - 1) // 24 + 1
    d["hour"] = pd.to_datetime(d["target_time"]).dt.hour
    keys = ["zone", "model", "issue_time", "day"]
    t_idx = d.groupby(keys)["y_true"].idxmax()
    p_idx = d.groupby(keys)["y_pred"].idxmax()
    t, p = d.loc[t_idx].set_index(keys), d.loc[p_idx].set_index(keys)
    out = pd.DataFrame({
        "peak_true": t["y_true"], "peak_pred": d.groupby(keys)["y_pred"].max(), "hour_true": t["hour"], "hour_pred": p["hour"],
        "actual_at_predicted_hour": p["y_true"],
    })
    out["peak_err"] = out["peak_pred"] - out["peak_true"]
    out["peak_err_pct"] = 100 * out["peak_err"] / out["peak_true"]
    out["hour_err"] = out["hour_pred"] - out["hour_true"]
    out["regret_pct"] = 100 * (out["peak_true"] - out["actual_at_predicted_hour"]) / out["peak_true"]
    return out.reset_index()


def actual_peak_margin(hourly: pd.DataFrame, zone: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """For each day: the actual maximum, the margin to the second-highest hour (%), and the number of hours within 1 % / 2 % of the maximum."""
    s = hourly[zone]
    rows = []
    for d in days:
        v = s.loc[d: d + pd.Timedelta("23h")].dropna()
        if len(v) < 24:
            continue
        srt = v.sort_values(ascending=False)
        rows.append({"day": d, "zone": zone, "peak": srt.iloc[0], "margin_to_2nd_pct": 100 * (srt.iloc[0] - srt.iloc[1]) / srt.iloc[0],
                     "hours_within_1pct": int((v >= 0.99 * srt.iloc[0]).sum()), "hours_within_2pct": int((v >= 0.98 * srt.iloc[0]).sum()),
                     "peak_hour": int(v.idxmax().hour)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Uncertainty-based alert levels
# --------------------------------------------------------------------------- #
ALERT_LEVELS = ["Confident alert", "Watch", "Clear"]


def alert_level(lo: pd.Series, hi: pd.Series, threshold: pd.Series) -> pd.Series:
    """Confident alert: lo >= thr; Clear: hi < thr; Watch otherwise. Rows with a missing bound or threshold -> NaN."""
    lvl = pd.Series(pd.Categorical([None] * len(lo), categories=ALERT_LEVELS), index=lo.index)
    ok = lo.notna() & hi.notna() & threshold.notna()
    lvl[ok & (lo >= threshold)] = "Confident alert"
    lvl[ok & (hi < threshold)] = "Clear"
    lvl[ok & (lo < threshold) & (hi >= threshold)] = "Watch"
    return lvl


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def alert_calibration(ev: pd.DataFrame, by: list[str], interval_level: int = 80) -> pd.DataFrame:
    """Observed frequency of a high-load hour within each alert level (Wilson CI), vs the frequency expected if calibrated.

    ``ev`` has y_true, threshold and lo_<level>/hi_<level>. Empty levels are reported with n = 0 and NaN rates.
    """
    lo, hi = f"lo_{interval_level}", f"hi_{interval_level}"
    d = ev.copy()
    d["level"] = alert_level(d[lo], d[hi], d["threshold"])
    d["event"] = d["y_true"] >= d["threshold"]
    one_sided = 1 - (1 - interval_level / 100) / 2  # 0.90 for an 80 % central interval
    expected = {"Confident alert": f">= {one_sided:.0%}", "Watch": "between", "Clear": f"<= {1 - one_sided:.0%}"}
    rows = []
    for key, g in d.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        for lvl in ALERT_LEVELS:
            s = g[g["level"] == lvl]
            n, k = len(s), int(s["event"].sum())
            lo_ci, hi_ci = wilson_interval(k, n)
            rows.append({**dict(zip(by, key)), "alert_level": lvl, "n_hours": n, "high_load_hours": k,
                         "event_rate_%": 100 * k / n if n else float("nan"), "wilson_low_%": 100 * lo_ci, "wilson_high_%": 100 * hi_ci,
                         "expected_if_calibrated": expected[lvl]})
    return pd.DataFrame(rows)
