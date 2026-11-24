"""Explainability of the selected LightGBM model (M7): grouped permutation importance and TreeSHAP by feature family.

Scope and honesty
-----------------
* Only LightGBM ``S0`` is explained. **Nothing comparable exists here for Chronos-2**: it is a pretrained transformer
  used zero-shot, and attributing its forecasts to its inputs would need a different method (e.g. ablating covariates,
  which the C0/C1/C2 comparison already does coarsely: calendar covariates lower the mean validation WAPE from 4.05 % to 3.88 %).
* Everything is computed on the **validation** block (1 Sep - 30 Oct 2017) with one model per zone fitted at
  2017-09-01 on rows whose target lies before that instant. The test block is not used.
* Importance describes what *this fitted model* relies on, not causal effects on electricity demand. Correlated
  families share credit: permuting one family leaves its information partly available through another
  (e.g. "recent level" and "same-hour lags" both carry the current load level).
* Families are permuted *jointly* (one row permutation applied to all columns of the family), so the importance of a
  family is not the sum of its single-feature importances.
* The model predicts ``y / scale`` (``scale`` = mean load of the last 168 h). ``scale`` is a multiplier outside the
  trees, so it belongs to no family; TreeSHAP values are in units of that relative target.

TreeSHAP values come from LightGBM itself (``predict(..., pred_contrib=True)``); no extra dependency is needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import horizon_bucket
from .models import LGBMDirect, _design

FEATURE_FAMILIES: dict[str, list[str]] = {
    "Recent load level (last 24 h)": ["last_obs", "mean_24", "mean_168", "std_24", "max_24", "min_24"],
    "Same-hour lags (1-7 days back)": ["same_hour_last", "same_hour_mean7", "lag_168", "src_is_weekend"],
    "Hour of day / day of week": ["hour_T", "dow_T", "is_weekend_T"],
    "Sunset / daylight": ["sunset_hour", "rel_sunset"],
    "Public holidays": ["is_holiday_T", "pre_holiday_T", "post_holiday_T", "src_is_holiday", "lag168_is_holiday"],
    "Ramadan": ["is_ramadan_T", "ramadan_day_T"],
    "Forecast step": ["h", "issue_hour", "day_offset"],
}


def family_of(feature: str) -> str:
    for fam, cols in FEATURE_FAMILIES.items():
        if feature in cols:
            return fam
    raise KeyError(f"feature {feature!r} belongs to no family")


def design_matrix(model: LGBMDirect, table: pd.DataFrame) -> pd.DataFrame:
    """The exact matrix the fitted point model sees (relative level features, ``mean_168`` dropped in relative mode)."""
    return _design(table, model.cols, model.config.relative_target)


def _predict(model: LGBMDirect, X: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    mult = table["scale"].to_numpy() if model.config.relative_target else 1.0
    return model.models["point"].predict(X) * mult


def _wape(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(y - f).sum() / np.abs(y).sum())


def grouped_permutation_importance(model: LGBMDirect, table: pd.DataFrame, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Increase in WAPE (percentage points) when all columns of one family are permuted jointly across the rows of ``table``.

    Returns one row per family with the mean and standard deviation over ``n_repeats`` permutations and the number of
    columns of the family that the model actually uses. A family whose columns are constant in ``table`` gets exactly 0.
    """
    X = design_matrix(model, table)
    y = table["y"].to_numpy()
    base = _wape(y, _predict(model, X, table))
    rng = np.random.default_rng(seed)
    rows = []
    for fam, cols in FEATURE_FAMILIES.items():
        used = [c for c in cols if c in X.columns]
        if not used:
            continue
        deltas = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            Xp[used] = X[used].to_numpy()[perm]
            deltas.append(100 * (_wape(y, _predict(model, Xp, table)) - base))
        rows.append({"family": fam, "n_features": len(used), "wape_increase_pp": float(np.mean(deltas)),
                     "wape_increase_sd_pp": float(np.std(deltas, ddof=1)) if n_repeats > 1 else 0.0, "baseline_wape_pct": 100 * base})
    return pd.DataFrame(rows).sort_values("wape_increase_pp", ascending=False).reset_index(drop=True)


def shap_values(model: LGBMDirect, table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """TreeSHAP contributions per feature (rows of ``table``) and the expected value, in relative-target units."""
    X = design_matrix(model, table)
    contrib = model.models["point"].predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=table.index), contrib[:, -1]


def shap_by_family(contrib: pd.DataFrame, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean |SHAP| per family (sum of the absolute per-feature contributions within a family, averaged over rows).

    With ``table`` the result is split by forecast-step bucket (1-6, 7-24, 25-48) as well as pooled.
    """
    fam_cols = {fam: [c for c in cols if c in contrib.columns] for fam, cols in FEATURE_FAMILIES.items()}
    fam_cols = {k: v for k, v in fam_cols.items() if v}
    per_row = pd.DataFrame({fam: contrib[cols].sum(axis=1).abs() for fam, cols in fam_cols.items()}, index=contrib.index)
    groups = {"all steps": per_row}
    if table is not None:
        b = horizon_bucket(table["h"].to_numpy()).to_numpy()
        for lab in ("1-6", "7-24", "25-48"):
            groups[f"steps {lab}"] = per_row[b == lab]
    rows = []
    for g, d in groups.items():
        m = d.mean()
        for fam, v in m.items():
            rows.append({"steps": g, "family": fam, "mean_abs_shap": float(v), "share_pct": float(100 * v / m.sum())})
    return pd.DataFrame(rows)


def gain_by_family(model: LGBMDirect) -> pd.DataFrame:
    """LightGBM split-gain importance summed by family (share in %), for comparison with the two methods above."""
    g = model.feature_importance("gain")
    fam = g.groupby(g.index.map(family_of)).sum()
    return pd.DataFrame({"family": fam.index, "gain_share_pct": 100 * fam.to_numpy() / fam.sum()}).sort_values("gain_share_pct", ascending=False).reset_index(drop=True)
