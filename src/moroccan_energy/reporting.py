"""Read-only accuracy summaries of the stored backtest forecasts across all three blocks (M4).

The headline result of the project is the **test** block (59 issue days, 1 Nov - 29 Dec 2017). This module adds a
secondary view over the warm-up, validation and test blocks so that a reader can see whether the model ordering
is stable across seasons. It never refits, re-selects or re-tunes anything, and it is not a new holdout: the
warm-up and validation scores of the tuned models are optimistic because hyper-parameters (LightGBM) and the
context length (Chronos-2) were chosen on the validation block before the warm-up forecasts were produced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BLOCK_ORDER = ["warmup", "val", "test"]

# What each block was used for in Phase 2 (and therefore how its score must be read).
BLOCK_ROLES = {
    "warmup": "development history (no selection on it); LightGBM hyper-parameters and the Chronos-2 context length were "
              "chosen on validation BEFORE these forecasts were produced, so tuned models are slightly optimistic here",
    "val": "tuning and model selection; optimistic for the selected variants by construction",
    "test": "frozen one-shot forecasts after selection (the headline); later inspected in notebook 02 and Phase 3A, "
            "so it is a used holdout that must not drive new choices",
}


def wape_pct(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """WAPE in percent: 100 * sum|y - f| / sum|y|."""
    y = np.asarray(y_true, dtype=float)
    f = np.asarray(y_pred, dtype=float)
    return float(100.0 * np.abs(y - f).sum() / np.abs(y).sum())


def wape_by_block(forecasts: pd.DataFrame, models: list[str] | None = None) -> pd.DataFrame:
    """Long table: one row per (period, model, zone) with WAPE %, number of issue days and number of rows.

    ``forecasts`` is the long frame of :func:`moroccan_energy.audit.load_forecasts` (needs ``period``).
    """
    d = forecasts if models is None else forecasts[forecasts["model"].isin(models)]
    if d.empty:
        raise ValueError("no forecasts for the requested models")
    rows = []
    for (period, model, zone), g in d.groupby(["period", "model", "zone"], sort=False):
        rows.append({"period": period, "model": model, "zone": zone, "wape_pct": wape_pct(g["y_true"], g["y_pred"]),
                     "n_issue_days": int(g["issue_time"].nunique()), "n_rows": int(len(g))})
    out = pd.DataFrame(rows)
    out["period"] = pd.Categorical(out["period"], categories=BLOCK_ORDER, ordered=True)
    return out.sort_values(["period", "model", "zone"]).reset_index(drop=True)


def mean_of_zones(long: pd.DataFrame) -> pd.DataFrame:
    """Wide table: rows = model, columns = period, values = mean over zones of the zone WAPE % (the headline statistic)."""
    m = long.groupby(["model", "period"], observed=True)["wape_pct"].mean().unstack("period")
    m.columns = pd.Index([str(c) for c in m.columns], name=None)
    return m[[c for c in BLOCK_ORDER if c in m.columns]]


def rank_stability(wide: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Rank (1 = lowest WAPE) of each of ``models`` within every block; shows whether the ordering is stable."""
    return wide.loc[models].rank(axis=0, method="min").astype(int)
