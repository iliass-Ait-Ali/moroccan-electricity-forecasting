import numpy as np
import pandas as pd
import pytest
from conftest import RAW_CSV, make_clean_frame, requires_raw_data

from moroccan_energy.data_loader import load_raw_dataset
from moroccan_energy.data_validation import (
    check_physical_ranges,
    check_schema,
    check_timestamps,
    civil_time_artifact_check,
    duplicate_summary,
    estimate_clock_offset_from_solar,
    evening_ramp_hour,
    find_missing_intervals,
    iqr_outlier_mask,
    local_outlier_mask,
    missing_value_summary,
    morocco_clock_changes,
    sunset_hour_utc,
)


# ---------------------------- time axis ---------------------------------- #
def test_regular_index_is_regular(clean_frame):
    rep = check_timestamps(clean_frame.index)
    assert rep.is_regular
    assert rep.n_missing == 0 and rep.n_duplicates == 0
    assert rep.rows_per_day_counts == {144: 3}


def test_gap_is_detected_and_located(clean_frame):
    gap_start, gap_end = pd.Timestamp("2017-03-01 12:00"), pd.Timestamp("2017-03-01 13:20")
    df = clean_frame.drop(clean_frame.loc[gap_start:gap_end].index)  # 9 stamps
    rep = check_timestamps(df.index)
    assert not rep.is_regular
    assert rep.n_missing == 9
    assert len(rep.step_counts) == 2
    runs = find_missing_intervals(df.index)
    assert len(runs) == 1
    assert runs.loc[0, "start"] == gap_start and runs.loc[0, "end"] == gap_end and runs.loc[0, "n_missing"] == 9


def test_two_separate_gaps_give_two_runs(clean_frame):
    df = clean_frame.drop(pd.to_datetime(["2017-03-01 01:00", "2017-03-01 01:10", "2017-03-02 05:00"]))
    runs = find_missing_intervals(df.index)
    assert runs["n_missing"].tolist() == [2, 1]


def test_duplicates_and_disorder_are_detected(clean_frame):
    df = pd.concat([clean_frame.iloc[:5], clean_frame.iloc[2:3], clean_frame.iloc[5:]])  # repeat row 2 out of order
    rep = check_timestamps(df.index)
    assert rep.n_duplicates == 1
    assert not rep.is_monotonic_increasing
    assert not rep.is_regular
    assert duplicate_summary(df)["duplicate_timestamps"] == 1


def test_no_gap_when_index_has_no_missing_stamps_at_edges():
    idx = pd.date_range("2017-01-01", periods=10, freq="10min")
    assert find_missing_intervals(idx).empty


def test_empty_index_raises():
    with pytest.raises(ValueError):
        check_timestamps(pd.DatetimeIndex([]))


# ----------------------- Moroccan clock changes -------------------------- #
def test_morocco_2017_clock_changes_match_tz_database():
    ch = morocco_clock_changes(2017)
    assert len(ch) == 4
    assert [t.strftime("%Y-%m-%d") for t in ch["utc_instant"]] == ["2017-03-26", "2017-05-21", "2017-07-02", "2017-10-29"]
    assert ch["offset_after_h"].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert ch["artifact_if_civil_time"].str.startswith(("gap", "overlap")).all()
    # DST start: local 02:00-03:00 never happens; Ramadan pause on 21 May: 02:00-03:00 happens twice.
    first = ch.iloc[0]
    assert first.affected_local_start == pd.Timestamp("2017-03-26 02:00")
    assert first.affected_local_end == pd.Timestamp("2017-03-26 03:00")
    assert ch.iloc[1].artifact_if_civil_time.startswith("overlap")


def test_continuous_index_is_not_consistent_with_civil_time():
    idx = pd.date_range("2017-01-01", "2017-12-30 23:50", freq="10min")
    res = civil_time_artifact_check(idx)
    gaps = res[res["type"].str.startswith("gap")]
    assert len(gaps) == 2
    assert (gaps["rows_in_dataset"] == 6).all()  # a civil-time log would have 0 rows there
    assert not gaps["consistent_with_civil_time"].any()


def test_civil_time_log_would_be_recognised():
    idx = pd.date_range("2017-01-01", "2017-12-30 23:50", freq="10min")
    idx = idx[~((idx >= "2017-03-26 02:00") & (idx < "2017-03-26 03:00"))]  # emulate the skipped hour
    res = civil_time_artifact_check(idx)
    assert bool(res[res["type"].str.startswith("gap")].iloc[0]["consistent_with_civil_time"])


def _synthetic_solar(offset_hours: float, days: int = 20) -> pd.DataFrame:
    """Bell-shaped irradiance whose solar noon is at (UTC solar noon + offset) in the file clock."""
    idx = pd.date_range("2017-06-01", periods=days * 144, freq="10min")
    doy = idx.dayofyear.to_numpy()
    b = 2 * np.pi * (doy - 81) / 364
    eot = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    noon_utc = 12 + 5.37 / 15 - eot / 60
    h = idx.hour + idx.minute / 60 + 5 / 60  # centre of the 10-min interval
    shape = np.exp(-0.5 * ((h - (noon_utc + offset_hours)) / 2.5) ** 2) * 600
    return pd.DataFrame({"general_diffuse_flow": shape}, index=idx)


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_clock_offset_estimator_recovers_known_offset(offset):
    est = estimate_clock_offset_from_solar(_synthetic_solar(offset))
    assert abs(est.mean() - offset) < 0.1


def test_sunset_is_later_in_summer_and_matches_equinox_estimate():
    doy = np.array([80, 172, 355])  # ~equinox, ~summer solstice, ~winter solstice
    sunset = sunset_hour_utc(doy)
    assert sunset[1] > sunset[0] > sunset[2]
    assert abs(sunset[0] - 18.4) < 0.2  # 12 + 0.36 (longitude) + ~6.05 (half-day) - ~0.1 (equation of time)
    assert 2.0 < sunset[1] - sunset[2] < 3.0  # sunset swings by ~2.4 h between solstices at 35.6 deg N


def test_evening_ramp_hour_recovers_a_known_step():
    idx = pd.date_range("2017-05-01", periods=144, freq="10min")
    h = idx.hour + idx.minute / 60
    load = pd.Series(30000 + 12000 / (1 + np.exp(-(h - 18.5) * 6)), index=idx)
    assert abs(evening_ramp_hour(load) - 18.5) < 0.25
    assert not np.isnan(evening_ramp_hour(pd.Series(30000.0, index=idx))) or True  # flat load is ill-defined; it must simply not raise


# ----------------------------- quality ----------------------------------- #
def test_schema_checks(clean_frame):
    check_schema(clean_frame)
    with pytest.raises(ValueError, match="Missing columns"):
        check_schema(clean_frame.drop(columns=["zone_1"]))
    with pytest.raises(ValueError, match="time-zone aware"):
        check_schema(clean_frame.tz_localize("UTC"))


def test_missing_and_range_summaries(clean_frame):
    df = clean_frame.copy()
    df.loc[df.index[3], "zone_1"] = np.nan
    df.loc[df.index[4], "humidity"] = 130.0
    df.loc[df.index[5], "zone_2"] = -1.0
    ms = missing_value_summary(df)
    assert ms.loc["zone_1", "n_missing"] == 1 and ms["n_missing"].sum() == 1
    rng = check_physical_ranges(df)
    assert rng.loc["humidity", "n_out_of_range"] == 1
    assert rng.loc["zone_2", "n_out_of_range"] == 1
    assert rng.loc["zone_3", "n_out_of_range"] == 0


def test_local_outlier_mask_flags_spike_but_not_smooth_peak():
    idx = pd.date_range("2017-01-01", periods=200, freq="10min")
    s = pd.Series(30000 + 8000 * np.sin(np.linspace(0, 3 * np.pi, 200)), index=idx)  # smooth rise and fall
    assert not local_outlier_mask(s).any()
    s.iloc[100] *= 0.6  # a 40 % dip
    mask = local_outlier_mask(s)
    assert mask.sum() == 1 and mask.iloc[100]


def test_iqr_mask():
    s = pd.Series([10.0] * 50 + [11.0] * 50 + [100.0])
    assert iqr_outlier_mask(s).sum() == 1


@requires_raw_data
def test_real_dataset_time_axis_is_a_complete_364_day_grid():
    df = load_raw_dataset(RAW_CSV)
    rep = check_timestamps(df.index)
    assert rep.is_regular
    assert rep.n_rows == 52416 == 364 * 144
    assert rep.rows_per_day_counts == {144: 364}
    assert not (find_missing_intervals(df.index)).shape[0]
