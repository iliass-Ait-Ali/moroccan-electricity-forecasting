"""M6: forecast() rejects every invalid input with a clear reason, applies the documented gap policy, and reproduces
the stored backtest forecasts for one issue day."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy import config
from moroccan_energy.calendar_features import CalendarCoverageError
from moroccan_energy.forecast import ForecastInputError, forecast, validate_history
from moroccan_energy.preprocessing import load_processed
from conftest import make_hourly_frame

ISSUE = pd.Timestamp("2017-04-20")          # synthetic frame covers 1 Mar - 9 May 2017


@pytest.fixture
def hist() -> pd.Series:
    return make_hourly_frame(days=70)["zone_1"].loc[: ISSUE - pd.Timedelta(hours=1)]


def _raises(match, *args, **kw):
    with pytest.raises(ForecastInputError, match=match):
        validate_history(*args, **kw)


# ------------------------------ happy path ------------------------------------------------------ #
def test_valid_history_gives_48_finite_steps(hist):
    out = forecast(hist, "zone_1", ISSUE, "snaive_mean7")
    assert len(out) == 48 and out["h"].tolist() == list(range(1, 49)) and np.isfinite(out["y_pred"]).all()
    assert (out["target_time"] == ISSUE + pd.to_timedelta(out["h"] - 1, unit="h")).all()
    assert out.attrs["input_report"]["n_missing_hours"] == 0 and out.attrs["input_report"]["gap_policy"] == "raise"


def test_dataframe_input_and_series_input_agree(hist):
    a = forecast(hist, "zone_1", ISSUE, "snaive_mean7")
    b = forecast(hist.to_frame("zone_1").assign(other=1.0), "zone_1", ISSUE, "snaive_mean7")
    pd.testing.assert_frame_equal(a, b)


# ------------------------------ structural errors ---------------------------------------------- #
def test_rejects_non_datetime_index(hist):
    _raises("DatetimeIndex", hist.reset_index(drop=True), "zone_1", ISSUE)


def test_rejects_timezone_aware_index(hist):
    _raises("timezone-naive", hist.tz_localize("UTC"), "zone_1", ISSUE)


def test_rejects_duplicates(hist):
    _raises("duplicate", pd.concat([hist.iloc[:10], hist.iloc[9:]]), "zone_1", ISSUE)


def test_rejects_unsorted(hist):
    _raises("sorted", hist.iloc[::-1], "zone_1", ISSUE)


def test_rejects_sub_hourly_timestamps(hist):
    h = hist.copy()
    h.index = h.index + pd.Timedelta(minutes=10)
    _raises("not on the hour", h, "zone_1", ISSUE + pd.Timedelta(minutes=10) - pd.Timedelta(minutes=10))


def test_rejects_non_numeric(hist):
    _raises("numeric", hist.astype(str), "zone_1", ISSUE)


def test_rejects_missing_zone_column(hist):
    _raises("no column", hist.to_frame("zone_2"), "zone_1", ISSUE)


def test_rejects_unknown_zone_and_model(hist):
    _raises("unknown zone", hist, "zone_9", ISSUE)
    _raises("unknown model", hist, "zone_1", ISSUE, model="prophet")


# ------------------------------ time contract (leakage) ---------------------------------------- #
def test_rejects_data_at_or_after_the_issue_time():
    full = make_hourly_frame(days=70)["zone_1"]
    _raises("at or after the issue time", full.loc[:ISSUE], "zone_1", ISSUE)
    _raises("at or after the issue time", full, "zone_1", ISSUE)


def test_rejects_history_that_stops_early(hist):
    _raises("last observation must be", hist.iloc[:-3], "zone_1", ISSUE)


def test_rejects_issue_time_not_at_midnight(hist):
    _raises("00:00", hist.loc[: ISSUE + pd.Timedelta(hours=5)], "zone_1", ISSUE + pd.Timedelta(hours=6))


def test_rejects_too_short_history(hist):
    _raises("at least 216 hours", hist.iloc[-200:], "zone_1", ISSUE, model="snaive_mean7")
    _raises("at least 672 hours", hist.iloc[-600:], "zone_1", ISSUE, model="lgbm_S0")


def test_rejects_targets_outside_the_holiday_calendar():
    h = make_hourly_frame(days=20, start="2018-01-12")["zone_1"].loc[: pd.Timestamp("2018-01-30 23:00")]
    with pytest.raises(CalendarCoverageError):
        validate_history(h, "zone_1", "2018-01-31", model="snaive_mean7")


# ------------------------------ values and gaps ------------------------------------------------- #
def test_rejects_infinite_and_non_positive_values(hist):
    h = hist.copy()
    h.iloc[100] = np.inf
    _raises("infinite", h, "zone_1", ISSUE)
    h = hist.copy()
    h.iloc[100] = 0.0
    _raises("zero or negative", h, "zone_1", ISSUE)


def test_gaps_raise_by_default(hist):
    _raises("missing hours", hist.drop(hist.index[500:502]), "zone_1", ISSUE)          # absent rows
    h = hist.copy()
    h.iloc[500] = np.nan
    _raises("missing hours", h, "zone_1", ISSUE)                                         # NaN value


def test_short_gaps_are_interpolated_and_reported(hist):
    gappy = hist.drop(hist.index[500:502])
    s, rep = validate_history(gappy, "zone_1", ISSUE, gap_policy="interpolate", max_gap_hours=2)
    assert rep.n_filled_hours == 2 and rep.longest_gap_hours == 2 and len(s) == len(hist)
    a, b = hist.iloc[499], hist.iloc[502]
    assert s.iloc[500] == pytest.approx(a + (b - a) / 3) and s.iloc[501] == pytest.approx(a + 2 * (b - a) / 3)
    out = forecast(gappy, "zone_1", ISSUE, "snaive_mean7", gap_policy="interpolate")
    assert out.attrs["input_report"]["n_filled_hours"] == 2


def test_long_gaps_and_edge_gaps_are_rejected_even_with_interpolation(hist):
    _raises("exceeds max_gap_hours", hist.drop(hist.index[500:505]), "zone_1", ISSUE, gap_policy="interpolate", max_gap_hours=2)
    h = hist.copy()
    h.iloc[-1] = np.nan
    _raises("touches the end", h, "zone_1", ISSUE, gap_policy="interpolate")
    h = hist.copy()
    h.iloc[0] = np.nan
    _raises("touches the start", h, "zone_1", ISSUE, gap_policy="interpolate")


def test_bad_policy_arguments(hist):
    _raises("gap_policy", hist, "zone_1", ISSUE, gap_policy="ffill")
    _raises("max_gap_hours", hist, "zone_1", ISSUE, gap_policy="interpolate", max_gap_hours=0)


# ------------------------------ parity with the stored backtest --------------------------------- #
PARITY_ISSUE = pd.Timestamp("2017-11-01")   # first day of a weekly refit block: the backtest model was fitted at this instant


@pytest.fixture(scope="module")
def real_history() -> pd.DataFrame:
    return load_processed(config.HOURLY_CSV).loc[: PARITY_ISSUE - pd.Timedelta(hours=1)]


def _stored(file: str, model: str, zone: str) -> pd.DataFrame:
    s = pd.read_csv(config.FORECASTS_DIR / f"{file}.csv.gz", parse_dates=["issue_time", "target_time"])
    return s[(s["model"] == model) & (s["zone"] == zone) & (s["issue_time"] == PARITY_ISSUE)].sort_values("h").reset_index(drop=True)


@pytest.mark.parametrize("model,file,zone", [("snaive_mean7", "baselines", "zone_2"), ("lgbm_S0", "lgbm_test", "zone_3")])
def test_parity_with_stored_backtest(real_history, model, file, zone):
    out = forecast(real_history, zone, PARITY_ISSUE, model)
    old = _stored(file, model, zone)
    assert (out["target_time"].to_numpy() == old["target_time"].to_numpy()).all()
    np.testing.assert_allclose(out["y_pred"], old["y_pred"], rtol=1e-12)
    if model == "lgbm_S0":
        assert out.attrs["input_report"]["n_train_rows"] == 169368          # as logged by the original refit (run.log)


_chronos_ready = importlib.util.find_spec("chronos") is not None and importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not _chronos_ready, reason="research extra (torch, chronos-forecasting) not installed")
def test_parity_with_stored_chronos_forecast(real_history):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")   # cached weights only; never download inside the test suite
    try:
        from moroccan_energy.chronos_model import load_pipeline
        pipe = load_pipeline()
    except Exception as exc:  # weights not cached
        pytest.skip(f"Chronos-2 weights unavailable: {exc}")
    out = forecast(real_history, "zone_1", PARITY_ISSUE, "chronos2_C1", chronos_pipeline=pipe)
    old = _stored("chronos_test", "chronos2_C1_ctx8192", "zone_1")
    np.testing.assert_allclose(out["y_pred"], old["y_pred"], rtol=1e-3)                # M3 tolerance for Chronos-2
    np.testing.assert_allclose(out["q_0.975"], old["q_0.975"], rtol=1e-3)


# ------------------------------ M8: the stored beyond-the-data forecast ------------------------- #
M8 = config.REPORTS_DIR / "m8" / "beyond_data_forecast.csv"


@pytest.mark.skipif(not M8.exists(), reason="M8 forecast not generated")
@pytest.mark.parametrize("model", ["snaive_mean7", "lgbm_S0"])
def test_stored_beyond_data_forecast_is_reproduced(model):
    hourly = load_processed(config.HOURLY_CSV)
    stored = pd.read_csv(M8, parse_dates=["issue_time", "target_time"])
    s = stored[(stored["model"] == model) & (stored["zone"] == "zone_2")].sort_values("h")
    new = forecast(hourly, "zone_2", "2017-12-31", model)
    assert new["target_time"].min() == hourly.index.max() + pd.Timedelta(hours=1)      # first target is the first missing hour
    np.testing.assert_allclose(new["y_pred"], s["y_pred"], rtol=1e-6)                   # stored with 6 decimals
