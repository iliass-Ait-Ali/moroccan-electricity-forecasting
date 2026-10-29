import numpy as np
import pandas as pd
import pytest
from conftest import RAW_CSV, make_clean_frame, requires_raw_data

from moroccan_energy.calendar_features import add_calendar_features, day_type
from moroccan_energy.data_loader import ZONE_COLUMNS, load_raw_dataset
from moroccan_energy.peak_analysis import annual_peaks, daily_peaks, flag_peak_hours, peak_events, peak_thresholds
from moroccan_energy.preprocessing import (
    add_anomaly_flags,
    rolling_origin_windows,
    to_hourly,
    verify_hourly_aggregation,
)


# --------------------------- hourly aggregation --------------------------- #
def test_power_is_averaged_not_summed():
    idx = pd.date_range("2017-05-01", periods=12, freq="10min")
    df = make_clean_frame("2017-05-01", 12)
    df[:] = 0.0
    df["zone_1"] = 1000.0  # constant 1000 kW
    h = to_hourly(df)
    assert (h["zone_1"] == 1000.0).all()  # NOT 6000
    assert len(h) == 2 and h.index[0] == idx[0]


def test_hour_is_left_labelled_and_uses_exactly_its_six_stamps():
    df = make_clean_frame("2017-05-01", 12)
    df["zone_1"] = np.arange(12, dtype=float)  # 0..5 in hour 0, 6..11 in hour 1
    h = to_hourly(df)
    assert h.loc["2017-05-01 00:00", "zone_1"] == pytest.approx(2.5)
    assert h.loc["2017-05-01 01:00", "zone_1"] == pytest.approx(8.5)
    assert h.loc["2017-05-01 00:00", "zone_1_max_10min"] == 5.0
    assert (h["n_obs"] == 6).all()


def test_incomplete_hour_becomes_nan_by_default_and_is_kept_when_allowed():
    df = make_clean_frame("2017-05-01", 18)
    df = df.drop(df.index[[7, 8]])  # hour 1 keeps 4 of 6 stamps
    strict = to_hourly(df)
    assert np.isnan(strict.loc["2017-05-01 01:00", "zone_1"])
    assert strict.loc["2017-05-01 01:00", "n_obs"] == 4
    assert not np.isnan(strict.loc["2017-05-01 00:00", "zone_1"])
    relaxed = to_hourly(df, min_obs=4)
    assert not np.isnan(relaxed.loc["2017-05-01 01:00", "zone_1"])
    assert relaxed.loc["2017-05-01 01:00", "zone_1"] == pytest.approx(df.loc["2017-05-01 01:00":, "zone_1"].iloc[:4].mean())


def test_fully_missing_hour_appears_as_nan_row_with_zero_obs():
    df = make_clean_frame("2017-05-01", 24)
    df = df.drop(df.loc["2017-05-01 01:00":"2017-05-01 01:50"].index)
    h = to_hourly(df)
    assert len(h) == 4  # the grid stays complete
    assert h.loc["2017-05-01 01:00", "n_obs"] == 0
    assert h.loc["2017-05-01 01:00", ZONE_COLUMNS].isna().all()


def test_unsorted_or_duplicated_input_is_rejected():
    df = make_clean_frame("2017-05-01", 12)
    with pytest.raises(ValueError):
        to_hourly(df.iloc[::-1])
    with pytest.raises(ValueError):
        to_hourly(pd.concat([df, df.iloc[:1]]).sort_index())
    with pytest.raises(ValueError):
        to_hourly(df, min_obs=0)


def test_verification_passes_on_correct_aggregation(clean_frame):
    h = to_hourly(clean_frame)
    checks = verify_hourly_aggregation(clean_frame, h)
    assert all(checks.values()), checks


def test_verification_catches_a_duplicated_observation(clean_frame):
    h = to_hourly(clean_frame)
    h.loc[h.index[3], "n_obs"] += 1  # pretend a row was counted twice
    assert not verify_hourly_aggregation(clean_frame, h)["all_rows_counted_once"]


def test_verification_catches_values_that_come_from_another_hour(clean_frame):
    h = to_hourly(clean_frame)
    h["zone_1"] = h["zone_1"].shift(-1)  # look-ahead leak: each hour holds the next hour's value
    checks = verify_hourly_aggregation(clean_frame, h)
    assert not checks["hours_use_only_their_own_interval"]


def test_anomaly_flags_mark_a_dip_and_leave_values_untouched(clean_frame):
    clean_frame["zone_1"] = 30000.0
    clean_frame.loc[clean_frame.index[50], "zone_1"] = 15000.0
    snapshot = clean_frame.copy()
    flags = add_anomaly_flags(clean_frame)
    assert flags["zone_1_anomaly"].sum() == 1 and flags["zone_1_anomaly"].iloc[50]
    assert flags.dtypes.eq(bool).all()
    pd.testing.assert_frame_equal(clean_frame, snapshot)


@requires_raw_data
def test_real_data_hourly_is_complete_and_verified():
    raw = load_raw_dataset(RAW_CSV)
    h = to_hourly(raw)
    assert len(h) == 364 * 24 == 8736
    assert (h["n_obs"] == 6).all()
    assert not h.isna().any().any()
    checks = verify_hourly_aggregation(raw, h)
    assert all(checks.values()), checks


# ---------------------------- rolling origin ------------------------------ #
def test_rolling_origin_windows_are_leak_free():
    idx = pd.date_range("2017-01-01", "2017-01-31 23:00", freq="1h")
    w = rolling_origin_windows(idx, "2017-01-10", "2017-01-31", horizon_hours=48, step_hours=24)
    assert len(w) > 0
    assert (w["last_observed_bin"] < w["first_target_bin"]).all()
    assert ((w["first_target_bin"] - w["last_observed_bin"]) == pd.Timedelta("1h")).all()
    assert ((w["last_target_bin"] - w["first_target_bin"]) == pd.Timedelta("47h")).all()
    assert w["last_target_bin"].max() <= idx.max()
    assert w["issue_time"].diff().dropna().eq(pd.Timedelta("24h")).all()
    # last issue time allowed: the whole 48 h window must still fit (31 Jan 23:00 is the last bin)
    assert w["issue_time"].max() == pd.Timestamp("2017-01-30 00:00")


def test_rolling_origin_rejects_inverted_range():
    idx = pd.date_range("2017-01-01", periods=100, freq="1h")
    with pytest.raises(ValueError):
        rolling_origin_windows(idx, "2017-01-05", "2017-01-02")


# ------------------------------ calendar ---------------------------------- #
def test_calendar_features_ramadan_and_holidays():
    idx = pd.date_range("2017-01-01", "2017-12-30 23:00", freq="1h")
    cal = add_calendar_features(pd.DataFrame(index=idx))
    days = cal.groupby(cal.index.normalize())[["is_ramadan", "is_public_holiday"]].first()
    assert days["is_ramadan"].sum() == 30
    assert days.loc["2017-05-27", "is_ramadan"] and days.loc["2017-06-25", "is_ramadan"]
    assert not days.loc["2017-05-26", "is_ramadan"] and not days.loc["2017-06-26", "is_ramadan"]
    assert cal.loc["2017-05-27 05:00", "ramadan_day"] == 1 and cal.loc["2017-06-25 05:00", "ramadan_day"] == 30
    assert days.loc["2017-12-01", "is_public_holiday"] and days.loc["2017-11-06", "is_public_holiday"]
    assert days["is_public_holiday"].sum() == 16
    assert cal.loc["2017-01-01 00:00", "is_weekend"]  # 1 Jan 2017 was a Sunday
    assert cal.loc["2017-01-02 00:00", "day_of_week"] == 0
    assert set(day_type(cal).unique()) == {"weekday", "weekend", "holiday"}


# --------------------------------- peaks ---------------------------------- #
def test_peak_helpers_on_known_series():
    idx = pd.date_range("2017-06-01", periods=48, freq="1h")
    h = pd.DataFrame({z: 100.0 for z in ZONE_COLUMNS}, index=idx)
    for z in ZONE_COLUMNS:
        h[z + "_max_10min"] = 110.0
    h.loc["2017-06-01 20:00", "zone_1"] = 500.0
    h.loc["2017-06-02 03:00":"2017-06-02 05:00", "zone_2"] = 300.0
    th = peak_thresholds(h, 0.95)
    flags = flag_peak_hours(h, th)
    assert flags["zone_1"].sum() >= 1 and flags.loc["2017-06-01 20:00", "zone_1"]
    ev = peak_events(flags["zone_2"])
    assert ev["duration_h"].max() == 3
    assert annual_peaks(h).loc["zone_1", "timestamp"] == pd.Timestamp("2017-06-01 20:00")
    dp = daily_peaks(h)
    assert dp.loc["2017-06-01", ("zone_1", "hour")] == 20 and dp.loc["2017-06-02", ("zone_2", "peak")] == 300.0
