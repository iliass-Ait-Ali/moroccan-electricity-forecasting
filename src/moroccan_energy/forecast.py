"""One 48-hour forecast from a user-supplied load history, with explicit input validation (M6).

Until M6 the only way to obtain a forecast was the backtest, which runs on the stored, already-validated hourly file.
:func:`forecast` is the entry point for *new* input: it validates the history, applies a documented gap policy, and
then runs exactly the frozen Phase 2 configuration of one of the three selected models.

Contract
--------
* ``history``: hourly load of one zone on the **file clock** (naive timestamps, about UTC+1, no DST jumps), either a
  Series or a DataFrame with a column named ``zone``. Each timestamp labels the hour ``[t, t + 1h)``; the value is the
  mean power over that hour (the unit of the training data, assumed kW).
* ``issue_time``: the forecast is issued at this instant. It must be **00:00** (the only issue hour evaluated in the
  backtest), and the last observation must be the hour ``issue_time - 1h``. Observations at or after ``issue_time``
  are rejected rather than dropped, because silently using them would be leakage.
* Output: 48 rows, ``target_time = issue_time + (h - 1) h`` for ``h = 1 .. 48``.

Validation rules (each violation raises :class:`ForecastInputError` with the reason)
--------------------------------------------------------------------------------------
1. ``DatetimeIndex``, timezone-naive, strictly increasing, no duplicate timestamps, every timestamp on the hour.
2. Values numeric, and every non-missing value finite and > 0 (a zone load of 0 or below is a metering fault here).
3. Regular hourly grid from the first to the last timestamp. Missing hours and NaN values are *gaps*.
4. Gap policy: ``"raise"`` (default) rejects any gap; ``"interpolate"`` fills runs of at most ``max_gap_hours``
   consecutive missing hours by linear interpolation in time and rejects longer runs or gaps touching either end.
   The number of filled hours is reported in ``result.attrs["input_report"]``.
5. Enough history: at least ``MIN_HISTORY_HOURS[model]`` hours before the issue time.
6. Calendar: every target hour (and the day after, for the pre-holiday flag) must lie inside the verified holiday
   calendar, otherwise :class:`~moroccan_energy.calendar_features.CalendarCoverageError` is raised.

Models (frozen in ``reports/phase2/``; nothing is tuned here)
--------------------------------------------------------------
* ``"snaive_mean7"``: mean of the same clock hour over the last 7 available days (selected baseline).
* ``"lgbm_S0"``: direct multi-horizon LightGBM, calendar + load history, validation-tuned parameters, fitted on every
  training row whose target lies strictly before the issue time (identical to a backtest refit at the issue time).
* ``"chronos2_C1"``: zero-shot Chronos-2 with known-future calendar covariates and an 8,192-hour context. Needs the
  ``research`` extra and the cached ``amazon/chronos-2`` weights; returns the native 2.5 / 10 / 50 / 90 / 97.5 % quantiles.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .backtest import training_rows
from .calendar_features import add_calendar_features, check_calendar_coverage
from .features import MIN_ORIGIN_POS, build_feature_table
from .models import BASELINES, LGBMConfig, LGBMDirect

MODELS = ("snaive_mean7", "lgbm_S0", "chronos2_C1")
MIN_HISTORY_HOURS = {"snaive_mean7": MIN_ORIGIN_POS, "lgbm_S0": 28 * 24, "chronos2_C1": MIN_ORIGIN_POS}
GAP_POLICIES = ("raise", "interpolate")
CHRONOS_CONTEXT_HOURS = 8192  # frozen in reports/phase2/chronos_context.json


class ForecastInputError(ValueError):
    """The history or the issue time violates the input contract of :func:`forecast`."""


@dataclass
class InputReport:
    first_timestamp: pd.Timestamp
    last_timestamp: pd.Timestamp
    n_hours: int
    n_missing_hours: int
    n_filled_hours: int
    longest_gap_hours: int
    gap_policy: str

    def as_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in self.__dict__.items()}


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _as_series(history: pd.Series | pd.DataFrame, zone: str) -> pd.Series:
    if isinstance(history, pd.DataFrame):
        if zone not in history.columns:
            raise ForecastInputError(f"history has no column {zone!r}; columns: {list(history.columns)}")
        s = history[zone]
    elif isinstance(history, pd.Series):
        s = history
    else:
        raise ForecastInputError(f"history must be a pandas Series or DataFrame, got {type(history).__name__}")
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ForecastInputError("history must have a DatetimeIndex")
    if s.index.tz is not None:
        raise ForecastInputError("history index must be timezone-naive on the file clock (about UTC+1, no DST); got "
                                 f"tz={s.index.tz}. Convert with .tz_convert('Etc/GMT-1').tz_localize(None) first")
    if not pd.api.types.is_numeric_dtype(s):
        raise ForecastInputError(f"history values must be numeric, got dtype {s.dtype}")
    return s.astype(float)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True values."""
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


def validate_history(history: pd.Series | pd.DataFrame, zone: str, issue_time: pd.Timestamp | str, model: str = "lgbm_S0",
                     gap_policy: str = "raise", max_gap_hours: int = 2) -> tuple[pd.Series, InputReport]:
    """Check ``history`` against the contract in the module docstring; return the regular hourly series and a report."""
    if model not in MODELS:
        raise ForecastInputError(f"unknown model {model!r}; expected one of {MODELS}")
    if zone not in config.ZONES:
        raise ForecastInputError(f"unknown zone {zone!r}; the models were built for {config.ZONES}")
    if gap_policy not in GAP_POLICIES:
        raise ForecastInputError(f"gap_policy must be one of {GAP_POLICIES}")
    if max_gap_hours < 1:
        raise ForecastInputError("max_gap_hours must be >= 1")
    t = pd.Timestamp(issue_time)
    if t.tz is not None:
        raise ForecastInputError("issue_time must be timezone-naive (file clock)")
    if t != t.normalize() + pd.Timedelta(hours=config.ISSUE_HOUR):
        raise ForecastInputError(f"issue_time must be at {config.ISSUE_HOUR:02d}:00 (the only issue hour evaluated); got {t}")

    s = _as_series(history, zone)
    idx = s.index
    if len(s) == 0:
        raise ForecastInputError("history is empty")
    if idx.has_duplicates:
        raise ForecastInputError(f"history has {int(idx.duplicated().sum())} duplicate timestamps, e.g. {idx[idx.duplicated()][0]}")
    if not idx.is_monotonic_increasing:
        raise ForecastInputError("history index is not sorted in increasing time order")
    off = idx[(idx.minute != 0) | (idx.second != 0) | (idx.nanosecond != 0) | (idx.microsecond != 0)]
    if len(off):
        raise ForecastInputError(f"{len(off)} timestamps are not on the hour (e.g. {off[0]}); aggregate to hourly means first")
    if idx[-1] >= t:
        raise ForecastInputError(f"history contains observations at or after the issue time ({idx[-1]} >= {t}); "
                                 "pass only data known at issue time: history.loc[:issue_time - 1h]")
    if idx[-1] != t - pd.Timedelta(hours=1):
        raise ForecastInputError(f"the last observation must be the hour before the issue time ({t - pd.Timedelta(hours=1)}); "
                                 f"history ends at {idx[-1]}")
    if np.isinf(s.to_numpy()).any():
        raise ForecastInputError("history contains infinite values")
    if (s.dropna() <= 0).any():
        first = s[s <= 0].index[0]
        raise ForecastInputError(f"history contains zero or negative load (first at {first}); treat it as a gap (NaN) if it is a metering fault")

    full = pd.date_range(idx[0], idx[-1], freq="1h")
    reg = s.reindex(full)
    missing = reg.isna().to_numpy()
    runs = _runs(missing)
    longest = max((n for _, n in runs), default=0)
    filled = 0
    if runs:
        if gap_policy == "raise":
            start, n = runs[0]
            raise ForecastInputError(f"history has {int(missing.sum())} missing hours in {len(runs)} gap(s); first gap: {n} h from "
                                     f"{full[start]}. Use gap_policy='interpolate' (max {max_gap_hours} h per gap) or repair the data")
        for start, n in runs:
            if start == 0 or start + n == len(full):
                raise ForecastInputError(f"a gap of {n} h touches the {'start' if start == 0 else 'end'} of the history "
                                         f"({full[start]}); it cannot be interpolated")
            if n > max_gap_hours:
                raise ForecastInputError(f"gap of {n} h from {full[start]} exceeds max_gap_hours={max_gap_hours}")
        reg = reg.interpolate(method="time", limit_area="inside")
        filled = int(missing.sum())

    need = MIN_HISTORY_HOURS[model]
    if len(reg) < need:
        raise ForecastInputError(f"{model} needs at least {need} hours of history before the issue time; got {len(reg)}")
    target_days = pd.date_range(t, periods=config.HORIZON, freq="1h").normalize()
    check_calendar_coverage([target_days.min(), target_days.max() + pd.Timedelta(days=1), reg.index[0].normalize() - pd.Timedelta(days=1)])
    rep = InputReport(first_timestamp=reg.index[0], last_timestamp=reg.index[-1], n_hours=len(reg), n_missing_hours=int(missing.sum()),
                      n_filled_hours=filled, longest_gap_hours=longest, gap_policy=gap_policy)
    return reg.rename(zone), rep


# --------------------------------------------------------------------------- #
# Model inputs
# --------------------------------------------------------------------------- #
def _model_frame(load: pd.Series, zone: str, issue_time: pd.Timestamp) -> pd.DataFrame:
    """History + 48 future hours (load NaN) with the columns :func:`build_feature_table` reads.

    Weather is not used by the selected models (S0 / C1); the columns exist only because the feature builder
    always computes the S1/S2 weather features. They are NaN, so any accidental use would show up as NaN output.
    """
    future = pd.date_range(issue_time, periods=config.HORIZON, freq="1h")
    idx = load.index.append(future)
    frame = pd.DataFrame({zone: np.r_[load.to_numpy(), np.full(config.HORIZON, np.nan)]}, index=idx)
    frame["temperature"] = np.nan
    frame["humidity"] = np.nan
    frame.index.name = "timestamp"
    return add_calendar_features(frame)


def selected_lgbm_config() -> LGBMConfig:
    """The frozen ``lgbm_S0`` configuration (validation-tuned parameters from ``reports/phase2/best_lgbm_params.json``)."""
    bp = json.loads((config.PHASE2_REPORT_DIR / "best_lgbm_params.json").read_text(encoding="utf-8"))
    return LGBMConfig(scenario="S0", objective=bp["objective"], params=bp["params"], train_stride=bp["train_stride"],
                      relative_target=bp["relative_target"])


def _long(rows: pd.DataFrame, zone: str, model: str, pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"zone": zone, "model": model, "issue_time": rows["issue_time"].to_numpy(), "h": rows["h"].astype(int).to_numpy(),
                         "target_time": rows["target_time"].to_numpy(), "y_pred": np.asarray(pred, dtype=float)})


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def forecast(history: pd.Series | pd.DataFrame, zone: str, issue_time: pd.Timestamp | str, model: str = "lgbm_S0", *,
             gap_policy: str = "raise", max_gap_hours: int = 2, chronos_pipeline=None) -> pd.DataFrame:
    """48-hour forecast of ``zone`` issued at ``issue_time`` from ``history`` (see the module docstring for the contract).

    Returns a long frame (``zone, model, issue_time, h, target_time, y_pred`` and, for Chronos-2, ``q_<level>``) whose
    ``attrs["input_report"]`` records what validation found and filled.
    """
    t = pd.Timestamp(issue_time)
    load, report = validate_history(history, zone, t, model, gap_policy, max_gap_hours)
    frame = _model_frame(load, zone, t)
    p = len(load)  # position of the issue time in `frame`
    n_train = None

    if model == "chronos2_C1":
        from .chronos_model import chronos_forecasts, load_pipeline

        pipe = chronos_pipeline if chronos_pipeline is not None else load_pipeline()
        out = chronos_forecasts(pipe, frame, zone, pd.DatetimeIndex([t]), mode="C1", context_hours=CHRONOS_CONTEXT_HOURS)
        out = out.drop(columns="y_true").assign(model=model)
    else:
        table = build_feature_table(frame, zone)
        rows = table[table["issue_pos"] == p]
        if model == "snaive_mean7":
            out = _long(rows, zone, model, rows[BASELINES["snaive_mean7"]].to_numpy())
        else:
            fitted = LGBMDirect(selected_lgbm_config()).fit(training_rows(table, t))
            out = _long(rows, zone, model, fitted.predict(rows)["point"].to_numpy())
            n_train = fitted.n_train_rows_
    if len(out) != config.HORIZON or not np.isfinite(out["y_pred"]).all():
        raise RuntimeError(f"internal error: expected {config.HORIZON} finite forecasts, got {len(out)}")
    out = out.reset_index(drop=True)
    out.attrs["input_report"] = {**report.as_dict(), "n_train_rows": n_train}
    return out


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    """``python -m moroccan_energy.forecast --zone zone_1 --issue 2017-11-01 [--model lgbm_S0] [--history CSV] [--out CSV]``.

    The history CSV needs a ``timestamp`` column and the zone column. Rows at or after ``--issue`` are cut off *explicitly*
    (and the number of removed rows is printed), because the library function itself refuses them.
    """
    import argparse

    ap = argparse.ArgumentParser(description="48-hour forecast of one zone with the frozen Phase 2 models")
    ap.add_argument("--zone", required=True, choices=list(config.ZONES))
    ap.add_argument("--issue", required=True, help="issue time, 00:00 of a day, e.g. 2017-11-01")
    ap.add_argument("--model", default="lgbm_S0", choices=list(MODELS))
    ap.add_argument("--history", default=str(config.HOURLY_CSV), help="hourly CSV with a 'timestamp' column (default: the stored Tetouan file)")
    ap.add_argument("--gap-policy", default="raise", choices=list(GAP_POLICIES))
    ap.add_argument("--max-gap-hours", type=int, default=2)
    ap.add_argument("--out", help="write the forecast to this CSV instead of printing it")
    a = ap.parse_args(argv)

    t = pd.Timestamp(a.issue)
    hist = pd.read_csv(a.history, index_col="timestamp", parse_dates=["timestamp"])
    cut = int((hist.index >= t).sum())
    hist = hist.loc[hist.index < t]
    if cut:
        print(f"note: {cut} rows at or after {t} were removed from the history (not known at issue time)")
    out = forecast(hist, a.zone, t, a.model, gap_policy=a.gap_policy, max_gap_hours=a.max_gap_hours)
    print("input report:", json.dumps(out.attrs["input_report"]))
    if a.out:
        out.to_csv(a.out, index=False, lineterminator="\n")
        print(f"wrote {len(out)} rows to {a.out}")
    else:
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
