"""Rolling-origin backtesting with weekly refits and strict purging.

* Issue times are 00:00 every day. Each forecast covers 48 hourly steps.
* Within a *block* of consecutive issue days the model is fitted once, at the block's first issue
  time (the *refit time*), on rows whose target lies strictly BEFORE the refit time. Everything
  used for training was therefore already observed when the real system would have been refitted.
* The long output frame has one row per (zone, model, issue, step).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import LGBMConfig, LGBMDirect, baseline_forecast, BASELINES

logger = logging.getLogger(__name__)

KEYS = ["zone", "model", "issue_time", "h", "target_time", "y_true", "y_pred"]


@dataclass(frozen=True)
class Block:
    """Issue days forecast by one model fitted at ``refit_time``."""

    name: str
    refit_time: pd.Timestamp
    issues: pd.DatetimeIndex


def make_blocks(name: str, first_issue: str | pd.Timestamp, last_issue: str | pd.Timestamp, block_days: int = 7) -> list[Block]:
    """Split daily issue times ``first_issue .. last_issue`` into consecutive blocks of ``block_days`` days."""
    issues = pd.date_range(pd.Timestamp(first_issue), pd.Timestamp(last_issue), freq="1D")
    if len(issues) == 0:
        raise ValueError("no issue times")
    blocks = []
    for i in range(0, len(issues), block_days):
        chunk = issues[i : i + block_days]
        blocks.append(Block(name, chunk[0], chunk))
    return blocks


def training_rows(table: pd.DataFrame, refit_time: pd.Timestamp) -> pd.DataFrame:
    """Rows usable at ``refit_time``: the target hour must lie strictly before the refit time."""
    return table[table["target_time"] < refit_time]


def eval_rows(table: pd.DataFrame, issues: pd.DatetimeIndex) -> pd.DataFrame:
    return table[table["issue_time"].isin(issues)]


def _to_long(rows: pd.DataFrame, model: str, y_pred: np.ndarray | pd.Series, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.DataFrame({
        "zone": rows["zone"].to_numpy(), "model": model, "issue_time": rows["issue_time"].to_numpy(),
        "h": rows["h"].astype(int).to_numpy(), "target_time": rows["target_time"].to_numpy(),
        "y_true": rows["y"].to_numpy(), "y_pred": np.asarray(y_pred, dtype=float),
    })
    if extra is not None:
        for c in extra.columns:
            out[c] = extra[c].to_numpy()
    return out


def run_baselines(table: pd.DataFrame, issues: pd.DatetimeIndex) -> pd.DataFrame:
    """All seasonal-naive baselines on the given issue times (no fitting, nothing to purge)."""
    rows = eval_rows(table, issues)
    return pd.concat([_to_long(rows, name, baseline_forecast(rows, name)) for name in BASELINES], ignore_index=True)


def run_lgbm(
    table: pd.DataFrame,
    config: LGBMConfig,
    blocks: list[Block],
    quantiles: tuple[float, ...] = (),
    model_name: str | None = None,
) -> pd.DataFrame:
    """Rolling-origin backtest of one LightGBM configuration over ``blocks`` (one refit per block)."""
    name = model_name or config.name()
    parts = []
    for b in blocks:
        train = training_rows(table, b.refit_time)
        model = LGBMDirect(config, quantiles).fit(train)
        rows = eval_rows(table, b.issues)
        if rows.empty:
            continue
        pred = model.predict(rows)
        extra = pred.drop(columns="point").rename(columns=lambda c: c.replace("q", "q_")) if quantiles else None
        parts.append(_to_long(rows, name, pred["point"], extra))
        logger.info("%s | %s | %s | refit %s | train rows %d | %d issues", rows["zone"].iloc[0], name, b.name,
                    b.refit_time.date(), model.n_train_rows_, len(b.issues))
    return pd.concat(parts, ignore_index=True)
