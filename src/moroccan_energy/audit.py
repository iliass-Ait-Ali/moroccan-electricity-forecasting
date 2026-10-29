"""Statistical and leakage audit of the stored 48-hour rolling forecasts (Phase 3A, Task A).

Nothing in this module trains or tunes a model, and nothing modifies a stored forecast. It only *reads*
forecasts and the hourly data and answers: are the forecasts structurally sound, were only chronologically
available inputs used, and how uncertain is a comparison between two models once the dependence between
overlapping forecasts is taken into account?

Why the dependence matters
--------------------------
Forecasts are issued every 24 h and cover 48 h, so every target hour is predicted twice (as step ``h`` of one
issue and step ``h + 24`` of the next). The errors of consecutive issues are therefore *not* independent: they
share targets, and level errors persist for days. Treating the 59 issue days as i.i.d. (the Phase 2 bootstrap)
understates uncertainty. We use moving-block and stationary bootstraps over issue days and a
Diebold-Mariano test with a HAC variance, and report how the conclusion changes with the assumed dependence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .features import SCENARIOS, build_feature_table, truncated_copy
from .intervals import rolling_conformal

logger = logging.getLogger(__name__)

PERIOD_START = {"warmup": "2017-06-01", "val": "2017-09-01", "test": "2017-11-01"}
ZONES = ["zone_1", "zone_2", "zone_3"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def period_of(issue_time: pd.Series) -> pd.Series:
    """'warmup' / 'val' / 'test' label of each issue time (by the frozen block boundaries)."""
    p = pd.Series("warmup", index=issue_time.index)
    p[issue_time >= PERIOD_START["val"]] = "val"
    p[issue_time >= PERIOD_START["test"]] = "test"
    return p


def load_forecasts(root: Path | str, with_quantiles: bool = False) -> pd.DataFrame:
    """All stored point forecasts (baselines, LightGBM, Chronos-2) in one long frame with a ``period`` column."""
    d = Path(root) / "data" / "processed" / "forecasts"
    read = lambda n: pd.read_csv(d / f"{n}.csv.gz", parse_dates=["issue_time", "target_time"])  # noqa: E731
    parts = [read("baselines")] + [read(f"lgbm_{p}") for p in ("warmup", "val", "test")] + [read(f"chronos_{p}") for p in ("warmup", "val", "test")]
    out = pd.concat(parts, ignore_index=True)
    if not with_quantiles:
        out = out.drop(columns=[c for c in out.columns if c.startswith("q_")])
    out["period"] = period_of(out["issue_time"])
    return out


def load_intervals(root: Path | str) -> pd.DataFrame:
    d = Path(root) / "data" / "processed" / "forecasts" / "intervals.csv.gz"
    out = pd.read_csv(d, parse_dates=["issue_time", "target_time"])
    out["period"] = period_of(out["issue_time"])
    out["method"] = out["model"].str.extract(r"__(\w+)$")[0]
    out["base_model"] = out["model"].str.replace(r"__\w+$", "", regex=True)
    return out


# --------------------------------------------------------------------------- #
# Structural checks
# --------------------------------------------------------------------------- #
@dataclass
class Check:
    name: str
    passed: bool
    detail: str

    def as_row(self) -> dict:
        return {"check": self.name, "passed": self.passed, "detail": self.detail}


def structural_checks(fc: pd.DataFrame, hourly: pd.DataFrame) -> list[Check]:
    """Integrity of the stored forecast table (keys, timing, truth values, identical coverage across models)."""
    out: list[Check] = []
    dup = int(fc.duplicated(["zone", "model", "issue_time", "h"]).sum())
    out.append(Check("unique (zone, model, issue, step)", dup == 0, f"{dup} duplicated keys"))
    bad_h = int((~fc["h"].between(1, 48)).sum())
    out.append(Check("steps are 1..48", bad_h == 0, f"{bad_h} rows outside 1..48"))
    not_midnight = int((fc["issue_time"].dt.hour != 0).sum())
    out.append(Check("every forecast is issued at 00:00", not_midnight == 0, f"{not_midnight} rows issued at another hour"))
    expected = fc["issue_time"] + pd.to_timedelta(fc["h"] - 1, unit="h")
    bad_t = int((expected != fc["target_time"]).sum())
    out.append(Check("target_time = issue_time + (step - 1) h", bad_t == 0, f"{bad_t} mismatches"))
    future_issue = int((fc["target_time"] < fc["issue_time"]).sum())
    out.append(Check("no target precedes its issue time", future_issue == 0, f"{future_issue} rows"))
    truth = np.empty(len(fc))
    for z in fc["zone"].unique():
        m = (fc["zone"] == z).to_numpy()
        truth[m] = hourly[z].reindex(fc.loc[m, "target_time"]).to_numpy()
    mism = int((~np.isclose(truth, fc["y_true"].to_numpy(), rtol=0, atol=1e-6)).sum())
    out.append(Check("y_true equals the hourly data at target_time", mism == 0, f"{mism} mismatches of {len(fc):,}"))
    nan_pred = int(fc["y_pred"].isna().sum())
    out.append(Check("no missing point forecast", nan_pred == 0, f"{nan_pred} NaN"))
    cnt = fc.groupby(["period", "zone", "model"]).size().groupby(level=[0, 1]).nunique()
    out.append(Check("all models cover identical rows per (period, zone)", bool((cnt == 1).all()), f"max distinct row counts = {int(cnt.max())}"))
    return out


def overlap_structure(fc: pd.DataFrame, model: str, zone: str, period: str) -> dict:
    """How many times each target hour is forecast (it should be twice: as step h and as step h + 24)."""
    d = fc[(fc["model"] == model) & (fc["zone"] == zone) & (fc["period"] == period)]
    mult = d.groupby("target_time").size()
    return {
        "rows": len(d), "unique_target_hours": int(mult.size),
        "target_hours_forecast_twice": int((mult == 2).sum()), "target_hours_forecast_once": int((mult == 1).sum()),
        "max_multiplicity": int(mult.max()),
    }


def non_overlapping_views(fc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Views in which every target hour appears at most once: day 1 only (steps 1-24) or day 2 only (steps 25-48)."""
    return {"pooled (48 steps; each target hour counted twice)": fc, "day 1 only (steps 1-24)": fc[fc["h"] <= 24], "day 2 only (steps 25-48)": fc[fc["h"] > 24]}


# --------------------------------------------------------------------------- #
# Chronological availability of inputs
# --------------------------------------------------------------------------- #
def feature_truncation_audit(hourly: pd.DataFrame, zones: list[str], issues: pd.DatetimeIndex, scenarios: tuple[str, ...] = ("S0", "S1")) -> pd.DataFrame:
    """For every issue time: erase everything observed from the issue time on and rebuild the deployable features.

    A feature that depends on information not available at the issue time would change; the audit counts those.
    """
    from .features import RAMADAN_COLS

    cols = sorted(set(sum((SCENARIOS[s] for s in scenarios), [])) | set(RAMADAN_COLS))
    rows = []
    for z in zones:
        n_changed, n_checked = 0, 0
        for t in issues:
            p = hourly.index.get_loc(t)
            full = build_feature_table(hourly, z, issue_positions=[p])
            cut = build_feature_table(truncated_copy(hourly, p), z, issue_positions=[p])
            a, b = full[cols].to_numpy(), cut[cols].to_numpy()
            same = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
            n_changed += int((~same).any(axis=1).sum())
            n_checked += len(full)
        rows.append({"zone": z, "issues_checked": len(issues), "feature_rows_checked": n_checked, "rows_with_changed_features": n_changed, "passed": n_changed == 0})
    return pd.DataFrame(rows)


class RecordingPipeline:
    """Stand-in for the Chronos-2 pipeline that records its inputs and returns a constant forecast (no GPU, no weights)."""

    def __init__(self) -> None:
        self.context: pd.DataFrame | None = None
        self.future: pd.DataFrame | None = None

    def predict_df(self, df, future_df=None, prediction_length=48, quantile_levels=None, **kw):
        self.context, self.future = df.copy(), None if future_df is None else future_df.copy()
        rows = []
        for item, g in df.groupby("item_id", sort=False):
            last = g["timestamp"].max()
            ts = pd.date_range(last + pd.Timedelta("1h"), periods=prediction_length, freq="1h")
            r = pd.DataFrame({"item_id": item, "timestamp": ts})
            for q in quantile_levels:
                r[str(q)] = float(g["target"].iloc[-1])
            r["predictions"] = float(g["target"].iloc[-1])
            rows.append(r)
        return pd.concat(rows, ignore_index=True)


def chronos_input_audit(hourly: pd.DataFrame, zone: str, issues: pd.DatetimeIndex, mode: str = "C2", context_hours: int = 2160) -> dict:
    """Capture exactly what would be sent to Chronos-2 and check its chronology.

    * every context timestamp is strictly before the issue time (the last one is issue - 1 h);
    * the forecast window starts at the issue time and covers 48 h;
    * future (known-in-advance) covariates are limited to calendar/sun quantities;
    * observed weather appears only in the context (past-only), never in the future frame.
    """
    from .chronos_model import CALENDAR_COVARIATES, PAST_COVARIATES, chronos_forecasts

    pipe = RecordingPipeline()
    chronos_forecasts(pipe, hourly, zone, issues, mode=mode, context_hours=context_hours)
    ctx, fut = pipe.context, pipe.future
    def issue_of(df: pd.DataFrame) -> pd.Series:
        ids = pd.Series(df["item_id"].unique())
        return pd.Series(pd.to_datetime(ids.str.split("|").str[1]).to_numpy(), index=ids.to_numpy())
    last_ctx = ctx.groupby("item_id")["timestamp"].max()
    gap = issue_of(ctx).reindex(last_ctx.index) - last_ctx
    res = {
        "mode": mode, "items": int(ctx["item_id"].nunique()),
        "last_context_hour_is_issue_minus_1h": bool((gap == pd.Timedelta("1h")).all()),
        "min_gap_context_to_issue_h": float(gap.min() / pd.Timedelta("1h")),
        "context_never_reaches_issue_time": bool((gap >= pd.Timedelta("1h")).all()),
    }
    if fut is not None:
        first_fut = fut.groupby("item_id")["timestamp"].min()
        res["future_window_starts_at_issue"] = bool((first_fut == issue_of(fut).reindex(first_fut.index)).all())
        res["future_window_hours"] = int(fut.groupby("item_id").size().max())
        extra = sorted(set(fut.columns) - {"item_id", "timestamp"})
        res["future_covariates"] = extra
        res["future_covariates_are_calendar_only"] = bool(set(extra) <= set(CALENDAR_COVARIATES))
        res["observed_weather_absent_from_future"] = not (set(extra) & set(PAST_COVARIATES))
    return res


def conformal_outcome_masking_audit(fc_model: pd.DataFrame, check_issues: list[pd.Timestamp], levels: tuple[int, ...] = (80, 95),
                                    conformal_fn=rolling_conformal) -> pd.DataFrame:
    """Re-compute rolling-conformal intervals with every outcome unknown at the issue time replaced by NaN.

    For an issue ``t`` an outcome (``y_true``) is unknown if its target hour is >= ``t``. If the stored
    intervals are valid for operational use they must be identical when those outcomes are hidden.
    ``fc_model`` is the forecast frame of ONE (zone, model). ``conformal_fn`` is injectable so the audit itself can be
    tested against a deliberately leaky implementation.
    """
    ref = conformal_fn(fc_model.drop(columns=["period"], errors="ignore"), levels=levels)
    rows = []
    for t in check_issues:
        masked = fc_model.drop(columns=["period"], errors="ignore").copy()
        masked.loc[masked["target_time"] >= t, "y_true"] = np.nan
        new = conformal_fn(masked, levels=levels)
        cols = [f"{k}_{lvl}" for lvl in levels for k in ("lo", "hi")]
        a = ref.loc[ref["issue_time"] == t, cols].to_numpy()
        b = new.loc[new["issue_time"] == t, cols].to_numpy()
        # y_true of the issue itself is masked by construction, the intervals must still be equal
        rows.append({"issue_time": t, "max_abs_difference": float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else np.nan,
                     "n_interval_rows": int(np.isfinite(a).all(axis=1).sum()), "identical": bool(np.allclose(a, b, equal_nan=True))})
    return pd.DataFrame(rows)


def conformal_calibration_windows(issues: pd.DatetimeIndex, lag_hours: int = 48, window_days: int = 28) -> pd.DataFrame:
    """Independent re-derivation of the calibration window used for every issue (for the audit table)."""
    rows = []
    issues = pd.DatetimeIndex(sorted(issues))
    for t in issues:
        hi = t - pd.Timedelta(hours=lag_hours)
        lo = hi - pd.Timedelta(days=window_days)
        cal = issues[(issues <= hi) & (issues > lo)]
        rows.append({"issue_time": t, "n_calibration_issues": len(cal),
                     "latest_calibration_issue": cal.max() if len(cal) else pd.NaT,
                     "latest_outcome_hour_used": (cal.max() + pd.Timedelta(hours=47)) if len(cal) else pd.NaT})
    out = pd.DataFrame(rows)
    out["outcome_complete_at"] = out["latest_outcome_hour_used"] + pd.Timedelta("1h")  # hourly bin H is complete at H + 1 h
    out["available_at_issue"] = out["outcome_complete_at"].isna() | (out["outcome_complete_at"] <= out["issue_time"])
    return out


# --------------------------------------------------------------------------- #
# Dependence between consecutive issues
# --------------------------------------------------------------------------- #
def daily_error_table(fc: pd.DataFrame, models: list[str], zone: str, period: str, steps: tuple[int, int] = (1, 48)) -> pd.DataFrame:
    """Per issue day: sum of absolute errors of each model and the sum of the actual load (for WAPE differences)."""
    d = fc[(fc["zone"] == zone) & (fc["period"] == period) & fc["model"].isin(models) & fc["h"].between(*steps)].copy()
    d["abs_err"] = (d["y_true"] - d["y_pred"]).abs()
    piv = d.pivot_table(index="issue_time", columns="model", values="abs_err", aggfunc="sum")
    piv["den"] = d[d["model"] == models[0]].groupby("issue_time")["y_true"].sum()
    return piv.dropna()


def error_dependence(fc: pd.DataFrame, model: str, zone: str, period: str, max_lag: int = 7) -> dict:
    """Autocorrelation of the daily relative error and the correlation of errors that share target hours."""
    d = fc[(fc["model"] == model) & (fc["zone"] == zone) & (fc["period"] == period)].copy()
    d["rel_err"] = (d["y_pred"] - d["y_true"]) / d["y_true"]
    daily = d.groupby("issue_time")["rel_err"].mean()
    acf = [float(daily.autocorr(k)) for k in range(1, max_lag + 1)]
    # errors for the SAME target hours, from consecutive issues: step h+24 of issue t-1 vs step h of issue t
    a = d[d["h"] > 24].assign(key=lambda x: x["target_time"]).set_index("key")["rel_err"]
    b = d[d["h"] <= 24].assign(key=lambda x: x["target_time"]).set_index("key")["rel_err"]
    j = pd.concat([a.rename("day2_of_previous_issue"), b.rename("day1_of_this_issue")], axis=1).dropna()
    return {"daily_error_acf_lag1_to_%d" % max_lag: acf,
            "corr_same_target_hours_day2_vs_day1": float(j.corr().iloc[0, 1]), "n_shared_target_hours": len(j)}


def effective_sample_size(x: np.ndarray, max_lag: int = 7) -> float:
    """n / (1 + 2 sum_k w_k rho_k) with Bartlett weights: the number of independent observations the series is worth.

    Capped at n: negative autocorrelation can formally give a value above n, which would be misleading to report.
    """
    x = np.asarray(x, float)
    n = len(x)
    xc = x - x.mean()
    denom = (xc @ xc) / n
    if denom == 0:
        return float(n)
    s = 0.0
    for k in range(1, max_lag + 1):
        rho = (xc[k:] @ xc[:-k]) / n / denom
        s += (1 - k / (max_lag + 1)) * rho
    return float(min(n, n / max(1.0 + 2 * s, 1.0 / n)))


# --------------------------------------------------------------------------- #
# Dependence-aware inference
# --------------------------------------------------------------------------- #
def moving_block_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of one moving-block bootstrap resample of a series of length n (blocks of consecutive days)."""
    block_len = max(1, min(block_len, n))
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, n_blocks)
    return np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap: geometric block lengths with the given mean, circular wrap-around."""
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    restart = rng.random(n) < p
    new = rng.integers(0, n, n)
    for i in range(1, n):
        idx[i] = new[i] if restart[i] else (idx[i - 1] + 1) % n
    return idx


def newey_west_variance_of_mean(d: np.ndarray, lag: int) -> float:
    d = np.asarray(d, float)
    n = len(d)
    dc = d - d.mean()
    v = dc @ dc / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    return float(v / n)


def diebold_mariano(d: np.ndarray, lag: int = 7, horizon_days: int = 2, hln: bool = True) -> tuple[float, float]:
    """Diebold-Mariano test of E[d] = 0 for a loss differential series d (one value per issue day).

    ``lag`` is the Newey-West truncation lag; ``horizon_days`` (= 2 for 48-h forecasts) enters the
    Harvey-Leybourne-Newbold small-sample correction. Returns (statistic, two-sided p-value from t(n-1)).
    """
    d = np.asarray(d, float)
    n = len(d)
    var = newey_west_variance_of_mean(d, lag)
    if var <= 0:
        return float("nan"), float("nan")
    stat = d.mean() / np.sqrt(var)
    if hln:
        stat *= np.sqrt((n + 1 - 2 * horizon_days + horizon_days * (horizon_days - 1) / n) / n)
    return float(stat), float(2 * (1 - stats.t.cdf(abs(stat), n - 1)))


def wape_difference_bootstrap(
    num_a: np.ndarray, num_b: np.ndarray, den: np.ndarray, method: str = "mbb", block: int = 7, n_boot: int = 4000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """CI for WAPE(A) - WAPE(B), in percentage points, resampling issue days jointly across zones.

    ``num_a``, ``num_b``, ``den`` have shape (n_days, n_zones): per-day sums of absolute errors and of actual
    load. The statistic is the mean over zones of the zone WAPE difference. ``method`` is 'mbb' (moving blocks of
    ``block`` days; ``block=1`` is the i.i.d. issue-day bootstrap of Phase 2) or 'stationary' (mean block length).
    """
    num_a, num_b, den = (np.atleast_2d(np.asarray(x, float).reshape(len(x), -1)) for x in (num_a, num_b, den))
    n = len(den)
    rng = np.random.default_rng(seed)

    def stat(ix: np.ndarray) -> float:
        return float(np.mean(num_a[ix].sum(0) / den[ix].sum(0) - num_b[ix].sum(0) / den[ix].sum(0)))

    point = stat(np.arange(n))
    draws = np.empty(n_boot)
    for i in range(n_boot):
        ix = moving_block_indices(n, block, rng) if method == "mbb" else stationary_bootstrap_indices(n, block, rng)
        draws[i] = stat(ix)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"diff_pp": 100 * point, "ci_low_pp": 100 * float(lo), "ci_high_pp": 100 * float(hi), "share_A_better_%": 100 * float(np.mean(draws < 0)),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def compare_models(
    fc: pd.DataFrame, a: str, b: str, zones: list[str], period: str, steps: tuple[int, int] = (1, 48), n_boot: int = 4000, seed: int = 0,
) -> pd.DataFrame:
    """WAPE(A) - WAPE(B) for several dependence assumptions, for each zone and for the mean of zones.

    Rows: i.i.d. issue days (Phase 2 method), moving blocks of 3, 7 and 14 days, stationary bootstrap (mean 7 days)
    and the Diebold-Mariano test with Newey-West lags 0, 1 and 7 on the per-day absolute-error differential.
    """
    tabs = {z: daily_error_table(fc, [a, b], z, period, steps) for z in zones}
    common = sorted(set.intersection(*(set(t.index) for t in tabs.values())))
    out = []
    unit_sets = {z: [z] for z in zones} | {"mean of zones": zones}
    for label, zs in unit_sets.items():
        na = np.column_stack([tabs[z].loc[common, a].to_numpy() for z in zs])
        nb = np.column_stack([tabs[z].loc[common, b].to_numpy() for z in zs])
        dn = np.column_stack([tabs[z].loc[common, "den"].to_numpy() for z in zs])
        methods = [("iid issue days (Phase 2)", "mbb", 1), ("moving block, 3 days", "mbb", 3), ("moving block, 7 days", "mbb", 7),
                   ("moving block, 14 days", "mbb", 14), ("stationary, mean 7 days", "stationary", 7)]
        for name, m, blk in methods:
            r = wape_difference_bootstrap(na, nb, dn, m, blk, n_boot=n_boot, seed=seed)
            out.append({"unit": label, "method": name, "n_issue_days": len(common), **r})
        # Diebold-Mariano on the daily loss differential (normalised by the day's actual load, averaged over zones)
        d = np.mean((na - nb) / dn, axis=1)
        for lag in (0, 1, 7):
            stat, p = diebold_mariano(d, lag=lag)
            out.append({"unit": label, "method": f"Diebold-Mariano, NW lag {lag}", "n_issue_days": len(common), "diff_pp": 100 * float(np.mean(
                na.sum(0) / dn.sum(0) - nb.sum(0) / dn.sum(0))), "ci_low_pp": np.nan, "ci_high_pp": np.nan, "share_A_better_%": np.nan,
                "excludes_zero": bool(p < 0.05) if np.isfinite(p) else False, "DM_statistic": stat, "p_value": p,
                "effective_n": effective_sample_size(d)})
    return pd.DataFrame(out)


def model_wape_ci(fc: pd.DataFrame, model: str, zones: list[str], period: str, steps: tuple[int, int] = (1, 48),
                  block: int = 7, n_boot: int = 4000, seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """WAPE of one model per zone and for the mean of zones, with a moving-block bootstrap CI over issue days."""
    tabs = {z: daily_error_table(fc, [model], z, period, steps) for z in zones}
    common = sorted(set.intersection(*(set(t.index) for t in tabs.values())))
    rng = np.random.default_rng(seed)
    num = np.column_stack([tabs[z].loc[common, model].to_numpy() for z in zones])
    den = np.column_stack([tabs[z].loc[common, "den"].to_numpy() for z in zones])
    n = len(common)
    draws = []
    for _ in range(n_boot):
        ix = moving_block_indices(n, block, rng)
        draws.append(num[ix].sum(0) / den[ix].sum(0))
    draws = np.array(draws)
    point = num.sum(0) / den.sum(0)
    rows = []
    for j, z in enumerate(zones):
        lo, hi = np.quantile(draws[:, j], [alpha / 2, 1 - alpha / 2])
        rows.append({"unit": z, "WAPE_%": 100 * point[j], "ci_low_%": 100 * lo, "ci_high_%": 100 * hi})
    m = draws.mean(1)
    lo, hi = np.quantile(m, [alpha / 2, 1 - alpha / 2])
    rows.append({"unit": "mean of zones", "WAPE_%": 100 * point.mean(), "ci_low_%": 100 * lo, "ci_high_%": 100 * hi})
    return pd.DataFrame(rows).assign(model=model, period=period, steps=f"{steps[0]}-{steps[1]}", block_days=block, n_issue_days=n)


def coverage_block_bootstrap(df: pd.DataFrame, level: int, block: int = 7, n_boot: int = 4000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Empirical coverage of the ``level`` % interval with a moving-block bootstrap CI over issue days.

    ``df`` must contain ``issue_time``, ``y_true``, ``lo_<level>`` and ``hi_<level>``; rows with a missing interval are
    dropped (no interval = not evaluated, never counted as a miss). Returns NaN fields when nothing can be evaluated.
    """
    d = df.dropna(subset=[f"lo_{level}", f"hi_{level}"]).copy()
    if d.empty:
        return {"coverage_%": np.nan, "ci_low_%": np.nan, "ci_high_%": np.nan, "n_rows": 0, "n_issue_days": 0}
    d["hit"] = ((d["y_true"] >= d[f"lo_{level}"]) & (d["y_true"] <= d[f"hi_{level}"])).astype(float)
    g = d.groupby(d["issue_time"].dt.normalize())["hit"].agg(["sum", "count"]).sort_index()
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        ix = moving_block_indices(len(g), block, rng)
        draws.append(s[ix].sum() / c[ix].sum())
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"coverage_%": 100 * s.sum() / c.sum(), "ci_low_%": 100 * lo, "ci_high_%": 100 * hi, "n_rows": int(c.sum()), "n_issue_days": len(g)}


def robustness_summary(cmp: pd.DataFrame) -> pd.DataFrame:
    """For one comparison table (output of ``compare_models``): how many dependence assumptions support a non-zero difference.

    Returns, per unit, the point difference, the number of methods whose interval (or DM test at 5 %) excludes zero, and
    the names of the methods that do not. A difference that survives every assumption is robust; one that disappears when
    blocks get longer or the HAC lag grows is fragile.
    """
    rows = []
    for unit, g in cmp.groupby("unit", sort=False):
        failing = g.loc[~g["excludes_zero"].astype(bool), "method"].tolist()
        rows.append({"unit": unit, "difference_pp": float(g["diff_pp"].iloc[0]), "methods_tried": len(g), "methods_excluding_zero": int(g["excludes_zero"].astype(bool).sum()),
                     "not_significant_under": "; ".join(failing) if failing else "none"})
    return pd.DataFrame(rows)
