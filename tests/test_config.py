"""M5: one source for the protocol constants, and a calendar that refuses dates it does not know."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy import config
from moroccan_energy.calendar_features import (
    CALENDAR_COVERAGE, HOLIDAYS, HOLIDAYS_2017, CalendarCoverageError, add_calendar_features, check_calendar_coverage)
from moroccan_energy.chronos_model import calendar_frame
from moroccan_energy.features import build_feature_table
from conftest import make_hourly_frame

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------ protocol constants -------------------------------------------- #
def test_periods_are_the_frozen_phase2_values():
    assert config.PERIODS == {"warmup": ("2017-06-01", "2017-08-30"), "val": ("2017-09-01", "2017-10-30"), "test": ("2017-11-01", "2017-12-29")}
    assert config.HORIZON == 48 and config.ZONES == ("zone_1", "zone_2", "zone_3")
    assert [len(config.issue_days(p)) for p in ("warmup", "val", "test")] == [91, 60, 59]
    with pytest.raises(ValueError):
        config.issue_days("holdout")


def test_periods_match_the_stored_forecast_files():
    stored = pd.read_csv(config.FORECASTS_DIR / "baselines.csv.gz", usecols=["issue_time", "period"], parse_dates=["issue_time"])
    for period, days in stored.groupby("period")["issue_time"]:
        assert pd.DatetimeIndex(sorted(days.unique())).equals(config.issue_days(period)), period


def test_paths_point_into_this_repository():
    assert config.PROJECT_ROOT == ROOT
    assert config.HOURLY_CSV.exists() and config.FORECASTS_DIR.is_dir() and config.PHASE2_REPORT_DIR.is_dir()


def test_logged_paths_never_contain_the_local_machine_layout(tmp_path):
    assert config.display_path(config.HOURLY_CSV) == "data/processed/tetouan_hourly.csv"
    assert config.display_path(tmp_path / "x.csv") == "x.csv"            # outside the repository: file name only


def test_committed_notebooks_contain_no_absolute_local_paths():
    for nb in (ROOT / "notebooks").glob("*.ipynb"):
        text = nb.read_text(encoding="utf-8")
        assert str(ROOT).replace("\\", "\\\\") not in text and str(ROOT.parent).replace("\\", "\\\\") not in text, nb.name


def test_block_boundaries_are_not_redefined_elsewhere():
    """The three literal PERIODS dictionaries that existed before M5 must not come back."""
    offenders = []
    for folder in ("src", "scripts", "app"):
        for f in (ROOT / folder).rglob("*.py"):
            if f.name == "config.py":
                continue
            text = f.read_text(encoding="utf-8")
            if '"2017-08-30"' in text or '"2017-10-30"' in text:
                offenders.append(str(f.relative_to(ROOT)))
    assert offenders == []


# ------------------------------ calendar coverage guard --------------------------------------- #
def test_2017_holiday_table_is_unchanged_and_january_2018_is_added():
    assert len(HOLIDAYS_2017) == 16 and (HOLIDAYS_2017["date"].dt.year == 2017).all()
    jan18 = HOLIDAYS[HOLIDAYS["date"].dt.year == 2018]
    assert list(jan18["date"].dt.strftime("%m-%d")) == ["01-01", "01-11"] and (jan18["kind"] == "fixed").all()
    assert CALENDAR_COVERAGE == (pd.Timestamp("2016-12-31"), pd.Timestamp("2018-01-31"))


@pytest.mark.parametrize("bad", ["2018-03-01", "2016-06-15", "2018-02-01"])
def test_dates_outside_the_calendar_raise_instead_of_getting_no_holiday(bad):
    idx = pd.date_range(bad, periods=24, freq="1h")
    with pytest.raises(CalendarCoverageError):
        add_calendar_features(pd.DataFrame(index=idx))
    with pytest.raises(CalendarCoverageError):
        check_calendar_coverage(idx)


def test_new_year_2018_is_flagged_inside_the_coverage():
    idx = pd.date_range("2017-12-30", "2018-01-31 23:00", freq="1h")
    cal = add_calendar_features(pd.DataFrame(index=idx))
    assert cal.loc["2018-01-01 12:00", "is_public_holiday"] and cal.loc["2018-01-11 12:00", "is_public_holiday"]
    assert not cal.loc["2017-12-31 12:00", "is_public_holiday"] and not cal["is_ramadan"].any()
    assert cal.loc["2018-01-01 12:00", "holiday_name"] == "New Year's Day"


def test_feature_table_refuses_a_frame_that_reaches_beyond_the_calendar():
    ok = make_hourly_frame(days=60, start="2017-12-01")[: (31 + 31) * 24 - 24]   # 1 Dec 2017 .. 30 Jan 2018 (+1 day still covered)
    build_feature_table(ok, "zone_1")
    too_long = make_hourly_frame(days=63, start="2017-12-01")                   # reaches 1 Feb 2018
    with pytest.raises(CalendarCoverageError):
        build_feature_table(too_long, "zone_1")


def test_pre_holiday_flag_sees_new_year_2018():
    h = make_hourly_frame(days=40, start="2017-11-23")                          # 23 Nov 2017 .. 1 Jan 2018
    t = build_feature_table(h, "zone_1")
    row = t[(t["target_time"] == pd.Timestamp("2017-12-31 18:00"))].iloc[0]
    assert row["pre_holiday_T"] == 1.0
    row = t[(t["target_time"] == pd.Timestamp("2018-01-01 18:00"))].iloc[0]
    assert row["is_holiday_T"] == 1.0 and row["pre_holiday_T"] == 0.0


def test_chronos_calendar_covariates_use_the_same_guard():
    h = make_hourly_frame(days=10, start="2018-01-25")
    with pytest.raises(CalendarCoverageError):
        calendar_frame(h)
    h = make_hourly_frame(days=10, start="2017-12-25")
    cal = calendar_frame(h)
    assert cal.loc["2018-01-01 05:00", "is_holiday"] == 1.0 and np.isfinite(cal.to_numpy()).all()
