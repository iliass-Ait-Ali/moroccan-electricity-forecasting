"""M10: the smart-meter audit helpers detect what they claim to detect (synthetic data), and the stored audit matches the files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy import smart_meter as SM

ROOT = Path(__file__).resolve().parents[1]
HAVE_RAW = all((SM.RAW_DIR / f.name).exists() for f in SM.FILES.values())


def _ts(stamps):
    return pd.Series(pd.to_datetime(stamps))


def test_jumps_classify_clock_changes_gaps_and_repeats():
    back = _ts(["2022-10-30 02:40", "2022-10-30 02:50", "2022-10-30 02:00", "2022-10-30 02:10"])
    fwd = _ts(["2023-04-23 01:40", "2023-04-23 01:50", "2023-04-23 03:00"])
    gap_not_clock = _ts(["2023-04-10 11:00", "2023-04-10 11:30", "2023-04-10 13:00"])          # +90 min at 30-min step, not at 03:00
    odd = _ts(["2023-04-11 12:00", "2023-04-11 12:14", "2023-04-11 12:14", "2023-04-11 11:14"])
    assert SM.jumps(back, 10)["kind"].tolist() == ["clock back 1 h"]
    assert SM.jumps(fwd, 10)["kind"].tolist() == ["clock forward 1 h"]
    assert SM.jumps(gap_not_clock, 30)["kind"].tolist() == ["gap of 2 step(s)"]
    assert SM.jumps(odd, 30)["kind"].tolist() == ["off-grid step", "repeated stamp", "backward jump"]


def test_midnight_redating_only_moves_midnights_that_follow_the_same_date():
    ts = _ts(["2023-01-09 23:00", "2023-01-09 23:30", "2023-01-09 00:00", "2023-01-10 00:30", "2023-01-11 00:00"])
    fixed, n = SM.redate_midnight(ts)
    assert n == 1 and fixed.iloc[2] == pd.Timestamp("2023-01-10 00:00") and fixed.iloc[4] == pd.Timestamp("2023-01-11 00:00")
    assert SM.grid_summary(fixed, 30)["missing_grid_points"] > 0      # 2023-01-10 01:00 .. 23:30 absent in this toy series


def test_grid_summary_counts_duplicates_missing_and_off_grid():
    ts = _ts(["2023-01-01 00:00", "2023-01-01 00:10", "2023-01-01 00:10", "2023-01-01 00:40", "2023-01-01 00:45"])
    g = SM.grid_summary(ts, 10)
    assert g["duplicate_stamps"] == 1 and g["off_grid_stamps"] == 1
    assert g["missing_grid_points"] == 2                                   # 00:20 and 00:30 (00:45 is off-grid, not a grid point)
    assert g["monotonic_as_published"] and not SM.grid_summary(ts.iloc[::-1], 10)["monotonic_as_published"]


def test_value_summary_and_zero_runs():
    df = pd.DataFrame({"timestamp": pd.date_range("2023-01-01", periods=12, freq="10min"),
                       "zone1": [5, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, ],
                       "zone2": [1, 0, 0, 0, 0, 0, 0, 2, 4, 5, 6, 7]}).astype({"zone1": float, "zone2": float})
    v = SM.value_summary(df, 10, flat_min_steps=5).set_index("zone")
    assert v.loc["zone1", "zeros"] == 6 and v.loc["zone1", "longest_zero_run_h"] == 1.0 and v.loc["zone1", "flatline_runs"] == 1
    assert v.loc["zone2", "flatline_runs"] == 0
    z = SM.all_zero_runs(df, 10, min_hours=1.0)
    assert len(z) == 1 and z["rows"].iloc[0] == 6 and z["start"].iloc[0] == pd.Timestamp("2023-01-01 00:10")


def test_profile_shift_recovers_a_one_hour_clock_fallback():
    idx = pd.date_range("2023-10-01", "2023-11-30 23:50", freq="10min")
    minutes = idx.hour * 60 + idx.minute
    event = pd.Timestamp("2023-10-29 03:00")
    behaviour = np.where(idx >= event, minutes + 60, minutes) % 1440              # after the event the file clock reads 1 h earlier
    load = pd.Series(100 + 30 * np.sin(2 * np.pi * (behaviour - 18 * 60) / 1440) + 10 * np.cos(4 * np.pi * behaviour / 1440))
    r = SM.profile_shift(pd.Series(idx), load, event, days=14, max_lag_min=180)
    assert r["shift_min"] == -60 and r["corr_at_best"] > 0.99
    control = SM.profile_shift(pd.Series(idx), load, pd.Timestamp("2023-10-12"), days=10, max_lag_min=180)
    assert control["shift_min"] == 0


@pytest.mark.skipif(not HAVE_RAW, reason="smart-meter files not downloaded (python scripts/audit_smart_meter.py)")
def test_real_files_checksums_and_stored_audit():
    for spec in SM.FILES.values():
        SM.verify(SM.RAW_DIR / spec.name, spec)
    grid = pd.read_csv(ROOT / "reports" / "m10" / "time_grid_summary.csv")
    for spec in SM.FILES.values():
        df = SM.read_raw(SM.RAW_DIR / spec.name, spec)
        g = SM.grid_summary(df["timestamp"], spec.step_min)
        stored = grid[(grid["city"] == spec.city) & (grid["version"] == "as published")].iloc[0]
        assert g["rows"] == stored["rows"] and g["duplicate_stamps"] == stored["duplicate_stamps"]
        assert g["missing_grid_points"] == stored["missing_grid_points"]
        if spec.step_min == 10:
            kinds = SM.jumps(df["timestamp"], 10)["kind"].value_counts().to_dict()
            assert kinds == {"clock back 1 h": 2, "clock forward 1 h": 2}
