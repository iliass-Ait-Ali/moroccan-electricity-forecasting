"""Prediction intervals: rolling split-conformal calibration of any point forecaster.

For an issue time ``t`` the calibration set contains only forecasts whose *whole 48-h window is already
observed* at ``t`` (issue time <= ``t - 48 h``) and that are at most ``window_days`` old. For each
horizon bucket we take the empirical quantiles of the **relative** residual ``(y - y_hat) / y_hat``
(load varies by a factor 3, so absolute residuals would be too wide at night and too narrow at the peak)
and set ``[y_hat * (1 + q_lo), y_hat * (1 + q_hi)]``. The finite-sample correction ``ceil((n+1)(1-a))/n``
is applied. No future information enters, so the intervals are valid for use in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import horizon_bucket


def _quantile_with_correction(r: np.ndarray, level: float) -> float:
    n = len(r)
    k = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(r, k, method="higher"))


def rolling_conformal(
    fc: pd.DataFrame,
    levels: tuple[int, ...] = (80, 95),
    window_days: int = 28,
    min_calibration_issues: int = 7,
    lag_hours: int = 48,
) -> pd.DataFrame:
    """Add ``lo_<level>`` / ``hi_<level>`` columns (rolling split-conformal) to a forecast frame of ONE (zone, model).

    Rows without enough calibration history get NaN (they are not silently widened).
    """
    d = fc.copy().sort_values(["issue_time", "h"]).reset_index(drop=True)
    d["bucket"] = horizon_bucket(d["h"]).to_numpy()
    d["rel_res"] = (d["y_true"] - d["y_pred"]) / d["y_pred"]
    issues = pd.DatetimeIndex(sorted(d["issue_time"].unique()))
    by_issue = {t: g for t, g in d.groupby("issue_time")}
    for lvl in levels:
        d[f"lo_{lvl}"], d[f"hi_{lvl}"] = np.nan, np.nan
    for t in issues:
        cal_issues = issues[(issues <= t - pd.Timedelta(hours=lag_hours)) & (issues > t - pd.Timedelta(hours=lag_hours) - pd.Timedelta(days=window_days))]
        if len(cal_issues) < min_calibration_issues:
            continue
        cal = pd.concat([by_issue[s] for s in cal_issues])
        cur = by_issue[t]
        for bucket, rows in cur.groupby("bucket"):
            r = cal.loc[cal["bucket"] == bucket, "rel_res"].dropna().to_numpy()
            if len(r) == 0:
                continue
            for lvl in levels:
                a = 1 - lvl / 100
                qlo = float(np.quantile(r, max(0.0, np.floor((a / 2) * (len(r) + 1)) / len(r)), method="lower"))
                qhi = _quantile_with_correction(r, 1 - a / 2)
                d.loc[rows.index, f"lo_{lvl}"] = rows["y_pred"] * (1 + qlo)
                d.loc[rows.index, f"hi_{lvl}"] = rows["y_pred"] * (1 + qhi)
    return d.drop(columns=["bucket", "rel_res"])


def intervals_from_quantiles(fc: pd.DataFrame, pairs: dict[int, tuple[str, str]]) -> pd.DataFrame:
    """Create ``lo_<level>`` / ``hi_<level>`` from native quantile columns, e.g. ``{80: ('q_0.1', 'q_0.9')}``."""
    d = fc.copy()
    for lvl, (lo, hi) in pairs.items():
        d[f"lo_{lvl}"], d[f"hi_{lvl}"] = d[lo], d[hi]
    return d
