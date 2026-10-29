"""Forecast-accuracy, peak-demand and prediction-interval metrics, and a day-block bootstrap.

The long forecast frame has one row per (zone, model, issue_time, h) with ``y_true`` and ``y_pred``
(and optional interval columns ``lo_80``, ``hi_80`` ... or quantile columns ``q_0.1`` ...).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_BUCKETS = [(1, 6), (7, 24), (25, 48)]


def horizon_bucket(h: pd.Series | np.ndarray) -> pd.Series:
    """Label steps as '1-6', '7-24' or '25-48'."""
    h = np.asarray(h)
    out = np.full(h.shape, "", dtype=object)
    for lo, hi in HORIZON_BUCKETS:
        out[(h >= lo) & (h <= hi)] = f"{lo}-{hi}"
    return pd.Series(out)


# --------------------------------------------------------------------------- #
# Point accuracy
# --------------------------------------------------------------------------- #
def mae(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.mean(np.abs(y - f)))


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - f) ** 2)))


def wape(y: np.ndarray, f: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|y-f| / sum|y|  (as a fraction)."""
    return float(np.sum(np.abs(y - f)) / np.sum(np.abs(y)))


def bias_pct(y: np.ndarray, f: np.ndarray) -> float:
    """Mean signed error as a fraction of mean load (positive = over-forecast)."""
    return float(np.mean(f - y) / np.mean(y))


def point_metrics(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """MAE, RMSE, WAPE and bias for each group of ``by`` columns."""
    def agg(g: pd.DataFrame) -> pd.Series:
        y, f = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        return pd.Series({"n": len(g), "MAE": mae(y, f), "RMSE": rmse(y, f), "WAPE_%": 100 * wape(y, f), "bias_%": 100 * bias_pct(y, f)})
    return df.groupby(by, observed=True).apply(agg, include_groups=False)


def relative_mae(df: pd.DataFrame, model: str, reference: str, by: list[str]) -> pd.Series:
    """MAE(model) / MAE(reference) per group, on identical rows (<1 means better than the reference)."""
    piv = df[df["model"].isin([model, reference])].pivot_table(index=[*by, "issue_time", "h"], columns="model", values="y_pred")
    truth = df.drop_duplicates([*by, "issue_time", "h"]).set_index([*by, "issue_time", "h"])["y_true"]
    both = piv.join(truth).dropna()
    err = pd.DataFrame({m: (both[m] - both["y_true"]).abs() for m in (model, reference)})
    g = err.groupby(level=by).mean()
    return (g[model] / g[reference]).rename(f"rMAE_vs_{reference}")


# --------------------------------------------------------------------------- #
# Peak demand
# --------------------------------------------------------------------------- #
def daily_peak_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (zone, model, issue, forecast day): actual and forecast daily maximum and the hour of each.

    Forecast day 1 = steps 1-24, day 2 = steps 25-48 (issues are at 00:00, so these are calendar days).
    """
    d = df.copy()
    d["day"] = (d["h"] - 1) // 24 + 1
    d["hour"] = pd.to_datetime(d["target_time"]).dt.hour
    keys = ["zone", "model", "issue_time", "day"]
    ti = d.loc[d.groupby(keys)["y_true"].idxmax()].set_index(keys)
    pi = d.loc[d.groupby(keys)["y_pred"].idxmax()].set_index(keys)
    out = pd.DataFrame({
        "peak_true": ti["y_true"], "peak_pred": d.groupby(keys)["y_pred"].max(),
        "hour_true": ti["hour"], "hour_pred": pi["hour"],
    })
    out["peak_err"] = out["peak_pred"] - out["peak_true"]
    out["peak_err_pct"] = 100 * out["peak_err"] / out["peak_true"]
    out["hour_err"] = out["hour_pred"] - out["hour_true"]
    return out.reset_index()


def peak_metrics(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Aggregate peak errors: MAE of the peak (kW and %), bias, share of days with the peak hour within +-1 h."""
    by = by or ["zone", "model"]
    pk = daily_peak_table(df)
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n_days": len(g), "peak_MAE": g["peak_err"].abs().mean(), "peak_MAPE_%": g["peak_err_pct"].abs().mean(),
            "peak_bias_%": g["peak_err_pct"].mean(), "peak_hour_within_1h_%": 100 * (g["hour_err"].abs() <= 1).mean(),
            "peak_hour_exact_%": 100 * (g["hour_err"] == 0).mean(),
        })
    return pk.groupby(by, observed=True).apply(agg, include_groups=False)


def high_load_hit_metrics(df: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """Hour-level detection of 'high-load' hours defined by a TRAINING-period threshold per zone.

    Returns precision, recall and F1 per (zone, model); NaN where there is nothing to detect.
    """
    rows = []
    for (zone, model), g in df.groupby(["zone", "model"]):
        thr = thresholds[zone]
        a, p = g["y_true"] >= thr, g["y_pred"] >= thr
        tp, fp, fn = int((a & p).sum()), int((~a & p).sum()), int((a & ~p).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * prec * rec / (prec + rec) if tp else (np.nan if (tp + fp + fn) == 0 else 0.0)
        rows.append({"zone": zone, "model": model, "threshold": thr, "actual_high_hours": int(a.sum()), "precision": prec, "recall": rec, "F1": f1})
    return pd.DataFrame(rows).set_index(["zone", "model"])


# --------------------------------------------------------------------------- #
# Prediction intervals
# --------------------------------------------------------------------------- #
def pinball_loss(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    """Winkler/interval score for a central (1-alpha) interval; lower is better."""
    pen = (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return float(np.mean(hi - lo + pen))


def interval_metrics(df: pd.DataFrame, level: int, by: list[str]) -> pd.DataFrame:
    """Coverage, mean width, relative width and interval score for the ``level`` % interval (columns lo_<level>, hi_<level>)."""
    lo, hi, alpha = f"lo_{level}", f"hi_{level}", 1 - level / 100
    d = df.dropna(subset=[lo, hi])
    def agg(g: pd.DataFrame) -> pd.Series:
        y = g["y_true"].to_numpy()
        return pd.Series({
            "n": len(g), f"coverage_{level}_%": 100 * float(((y >= g[lo]) & (y <= g[hi])).mean()),
            "mean_width": float((g[hi] - g[lo]).mean()), "rel_width_%": 100 * float((g[hi] - g[lo]).mean() / g["y_true"].mean()),
            "interval_score": interval_score(y, g[lo].to_numpy(), g[hi].to_numpy(), alpha),
        })
    return d.groupby(by, observed=True).apply(agg, include_groups=False)


# --------------------------------------------------------------------------- #
# Uncertainty of a metric: bootstrap over issue days
# --------------------------------------------------------------------------- #
def day_block_bootstrap(
    df: pd.DataFrame, metric, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Point value and percentile CI of ``metric(frame)`` when whole issue days are resampled.

    Hours of one forecast are strongly dependent, and consecutive forecasts overlap in what they
    predict, so the independent unit is the day (block), not the hour.
    """
    days = df["issue_time"].dt.normalize() if np.issubdtype(df["issue_time"].dtype, np.datetime64) else pd.to_datetime(df["issue_time"]).dt.normalize()
    codes, uniq = pd.factorize(days)
    groups = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    y, f = df["y_true"].to_numpy(), df["y_pred"].to_numpy()
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        stats.append(metric(y[idx], f[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return metric(y, f), float(lo), float(hi)


def paired_day_bootstrap(
    a: pd.DataFrame, b: pd.DataFrame, metric=wape, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float, float]:
    """metric(a) - metric(b) on identical rows with whole-day resampling.

    Returns (difference, CI low, CI high, share of resamples in which a is better, i.e. difference < 0).
    """
    m = a.merge(b, on=["zone", "issue_time", "h"], suffixes=("_a", "_b"))
    codes, uniq = pd.factorize(pd.to_datetime(m["issue_time"]).dt.normalize())
    groups = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    y, fa, fb = m["y_true_a"].to_numpy(), m["y_pred_a"].to_numpy(), m["y_pred_b"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(metric(y[idx], fa[idx]) - metric(y[idx], fb[idx]))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return metric(y, fa) - metric(y, fb), float(lo), float(hi), float(np.mean(np.array(diffs) < 0))
