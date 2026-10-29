import pandas as pd
import pytest

from moroccan_energy.features import (
    CALENDAR_COLS, HISTORY_COLS, HORIZON, MIN_ORIGIN_POS, RAMADAN_COLS, SCENARIOS, WEATHER_ORACLE_COLS,
    WEATHER_S1_COLS, build_feature_table, scenario_columns, truncated_copy)


def test_table_shape_and_keys(hourly_frame):
    n = len(hourly_frame)
    t = build_feature_table(hourly_frame, "zone_1")
    # issues whose 48 h window would run past the data are cut row by row
    assert len(t) == sum(min(HORIZON, n - p) for p in range(MIN_ORIGIN_POS, n))
    assert t["h"].between(1, HORIZON).all()
    assert (t["target_pos"] == t["issue_pos"] + t["h"] - 1).all()
    assert (t["target_time"] - t["issue_time"] == pd.to_timedelta(t["h"] - 1, unit="h")).all()
    assert (t["y"].to_numpy() == hourly_frame["zone_1"].to_numpy()[t["target_pos"]]).all()


def test_no_month_or_day_of_year_features():
    for s in SCENARIOS:
        cols = scenario_columns(s)
        assert not any(c in cols for c in ("month", "day_of_year", "doy", "month_T"))


@pytest.mark.parametrize("issue", ["2017-03-15 00:00", "2017-04-02 00:00", "2017-04-20 00:00"])
def test_truncation_test_history_and_s1_features_use_only_the_past(hourly_frame, issue):
    """Features built with all data after t-1h erased must equal those built with the full series."""
    p = hourly_frame.index.get_loc(pd.Timestamp(issue))
    full = build_feature_table(hourly_frame, "zone_2", issue_positions=[p])
    cut = build_feature_table(truncated_copy(hourly_frame, p), "zone_2", issue_positions=[p])
    cols = CALENDAR_COLS + HISTORY_COLS + WEATHER_S1_COLS + RAMADAN_COLS
    pd.testing.assert_frame_equal(full[cols], cut[cols], check_exact=False)
    assert full[cols].notna().all().all()


def test_oracle_weather_columns_do_leak_by_design(hourly_frame):
    p = hourly_frame.index.get_loc(pd.Timestamp("2017-04-02 00:00"))
    cut = build_feature_table(truncated_copy(hourly_frame, p), "zone_1", issue_positions=[p])
    assert cut[WEATHER_ORACLE_COLS].isna().all().all()  # they would be unavailable in production
    assert not any(c in scenario_columns("S0") + scenario_columns("S1") for c in WEATHER_ORACLE_COLS)


def test_same_hour_lag_rule(hourly_frame):
    """For step h the same-hour feature is the latest observation of that clock hour: 24 h back for h<=24, 48 h for h>24."""
    p = hourly_frame.index.get_loc(pd.Timestamp("2017-04-02 00:00"))
    t = build_feature_table(hourly_frame, "zone_1", issue_positions=[p])
    y = hourly_frame["zone_1"].to_numpy()
    for h in (1, 12, 24, 25, 48):
        row = t[t["h"] == h].iloc[0]
        q = p + h - 1
        lag = 24 if h <= 24 else 48
        assert row["same_hour_last"] == y[q - lag]
        assert q - lag <= p - 1  # observed before the issue time
        assert row["lag_168"] == y[q - 168]


def test_mean_features_cover_exactly_the_last_hours(hourly_frame):
    p = hourly_frame.index.get_loc(pd.Timestamp("2017-04-02 00:00"))
    t = build_feature_table(hourly_frame, "zone_1", issue_positions=[p]).iloc[0]
    y = hourly_frame["zone_1"].to_numpy()
    assert t["last_obs"] == y[p - 1]
    assert t["mean_24"] == pytest.approx(y[p - 24 : p].mean())
    assert t["mean_168"] == pytest.approx(y[p - 168 : p].mean())
    assert t["scale"] == t["mean_168"]


def test_early_issue_positions_are_rejected(hourly_frame):
    with pytest.raises(ValueError):
        build_feature_table(hourly_frame, "zone_1", issue_positions=[10])


def test_calendar_features_of_the_target_hour(hourly_frame):
    t = build_feature_table(hourly_frame, "zone_1", issue_positions=[MIN_ORIGIN_POS])
    r = t[t["h"] == 5].iloc[0]
    ts = r["target_time"]
    assert r["hour_T"] == ts.hour and r["dow_T"] == ts.dayofweek
    assert r["is_weekend_T"] == float(ts.dayofweek >= 5)
    assert 0 <= r["sunset_hour"] - 12 <= 10
