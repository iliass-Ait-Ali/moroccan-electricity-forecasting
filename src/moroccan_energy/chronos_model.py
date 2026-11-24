"""Zero-shot Chronos-2 forecasts with the same issue-time discipline as the other models.

Requires ``chronos-forecasting>=2.0`` (installed in the project's ``.venv``; see README). The model is
used **zero-shot**: nothing is fitted on this dataset, so there is nothing to purge. Leakage is still
controlled strictly:

* the context of an issue at position ``p`` is ``hourly[p - context_hours : p]`` only (observed up to ``t - 1h``);
* *known-future covariates* are limited to calendar/sun quantities (deterministic or officially announced);
* *past-only covariates* (observed temperature and humidity) are passed in the context only, never for the
  forecast window, so they correspond to scenario S1 (deployable).

Modes
-----
``C0``  univariate target only
``C1``  + known-future calendar covariates
``C2``  + known-future calendar covariates + past-only observed temperature and humidity
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .calendar_features import check_calendar_coverage, holiday_dates
from .config import HORIZON
from .data_validation import sunset_hour_utc
from .features import FILE_CLOCK_OFFSET_H

logger = logging.getLogger(__name__)

MODEL_ID = "amazon/chronos-2"
QUANTILES = [0.025, 0.1, 0.5, 0.9, 0.975]
CALENDAR_COVARIATES = ["hour", "day_of_week", "is_weekend", "is_holiday", "is_ramadan", "ramadan_day", "rel_sunset"]
PAST_COVARIATES = ["temperature", "humidity"]
MODES = ("C0", "C1", "C2")


def load_pipeline(device: str | None = None):
    """Load the pretrained Chronos-2 pipeline (downloads the weights on first use)."""
    import torch
    from chronos import Chronos2Pipeline

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    logger.info("Loading %s on %s", MODEL_ID, device)
    return Chronos2Pipeline.from_pretrained(MODEL_ID, device_map=device)


def calendar_frame(hourly: pd.DataFrame) -> pd.DataFrame:
    """Known-future covariates for every hour of ``hourly`` (deterministic / announced in advance)."""
    idx = hourly.index
    check_calendar_coverage([idx[0], idx[-1]])
    hol = holiday_dates()
    sunset = sunset_hour_utc(idx.dayofyear.to_numpy()) + FILE_CLOCK_OFFSET_H
    return pd.DataFrame({
        "hour": idx.hour.astype(float), "day_of_week": idx.dayofweek.astype(float),
        "is_weekend": (idx.dayofweek >= 5).astype(float),
        "is_holiday": pd.Series(idx.normalize(), index=idx).isin(hol).astype(float).to_numpy(),
        "is_ramadan": hourly["is_ramadan"].astype(float).to_numpy(), "ramadan_day": hourly["ramadan_day"].astype(float).to_numpy(),
        "rel_sunset": idx.hour + 0.5 - sunset,
    }, index=idx)


def chronos_forecasts(
    pipeline,
    hourly: pd.DataFrame,
    zone: str,
    issues: pd.DatetimeIndex,
    mode: str = "C1",
    context_hours: int = 2160,
    horizon: int = HORIZON,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Forecast ``horizon`` hours from every issue time; long format with quantile columns ``q_<level>``."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cal = calendar_frame(hourly)
    ctx_frames, fut_frames, truth = [], [], {}
    for t in issues:
        p = hourly.index.get_loc(t)
        if p + horizon > len(hourly):
            continue
        lo = max(0, p - context_hours)
        item = f"{zone}|{t:%Y-%m-%d %H:%M}"
        c = pd.DataFrame({"item_id": item, "timestamp": hourly.index[lo:p], "target": hourly[zone].to_numpy()[lo:p]})
        if mode in ("C1", "C2"):
            for col in CALENDAR_COVARIATES:
                c[col] = cal[col].to_numpy()[lo:p]
        if mode == "C2":
            for col in PAST_COVARIATES:
                c[col] = hourly[col].to_numpy()[lo:p]
        ctx_frames.append(c)
        if mode in ("C1", "C2"):
            f = pd.DataFrame({"item_id": item, "timestamp": hourly.index[p : p + horizon]})
            for col in CALENDAR_COVARIATES:
                f[col] = cal[col].to_numpy()[p : p + horizon]
            fut_frames.append(f)
        truth[item] = hourly[zone].to_numpy()[p : p + horizon]
    if not ctx_frames:
        raise ValueError("no usable issue times")
    context = pd.concat(ctx_frames, ignore_index=True)
    future = pd.concat(fut_frames, ignore_index=True) if fut_frames else None
    pred = pipeline.predict_df(context, future_df=future, prediction_length=horizon, quantile_levels=QUANTILES,
                               batch_size=batch_size, target="target", freq="h")
    pred = pred.sort_values(["item_id", "timestamp"]).reset_index(drop=True)
    pred["h"] = pred.groupby("item_id").cumcount() + 1
    pred["issue_time"] = pd.to_datetime(pred["item_id"].str.split("|").str[1])
    pred["y_true"] = [truth[i][h - 1] for i, h in zip(pred["item_id"], pred["h"])]
    out = pd.DataFrame({
        "zone": zone, "model": f"chronos2_{mode}_ctx{context_hours}", "issue_time": pred["issue_time"], "h": pred["h"],
        "target_time": pred["timestamp"], "y_true": pred["y_true"], "y_pred": pred["0.5"].astype(float),
    })
    for q in QUANTILES:
        out[f"q_{q}"] = pred[str(q)].astype(float).to_numpy()
    return out
