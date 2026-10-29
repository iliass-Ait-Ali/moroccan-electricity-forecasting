import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy.diagnostics import (
    attach_weather, bin_values, episode_of, forecast_day_errors, issue_context, level_shape_summary, weather_bins_from_training,
    wape_bias_by, zone_transfer_check)

ROOT = Path(__file__).resolve().parents[1]


def _day(err, issue="2017-04-10", zone="z", model="m"):
    t0 = pd.Timestamp(issue)
    h = np.arange(1, 49)
    y = np.full(48, 100.0)
    return pd.DataFrame({"zone": zone, "model": model, "issue_time": t0, "h": h, "target_time": t0 + pd.to_timedelta(h - 1, unit="h"),
                         "y_true": y, "y_pred": y + err})


def test_pure_level_error_is_all_level():
    d = forecast_day_errors(_day(np.full(48, 7.0)))
    assert (d["level_err"] == 7.0).all() and np.allclose(d["shape_rmse"], 0) and np.allclose(d["sse_level_share"], 1)
    assert np.allclose(d["level_err_pct"], 7.0)


def test_pure_shape_error_has_no_level_component():
    shape = np.tile(np.r_[np.full(12, 5.0), np.full(12, -5.0)], 2)
    d = forecast_day_errors(_day(shape))
    assert np.allclose(d["level_err"], 0) and np.allclose(d["shape_rmse"], 5.0) and np.allclose(d["sse_level_share"], 0)


def test_mixed_error_shares_add_up():
    err = np.tile(np.r_[np.full(12, 8.0), np.full(12, 2.0)], 2)         # level 5, shape +-3
    d = forecast_day_errors(_day(err))
    assert np.allclose(d["level_err"], 5.0) and np.allclose(d["shape_rmse"], 3.0)
    assert np.allclose(d["sse_level_share"], 24 * 25 / (12 * 64 + 12 * 4))
    s = level_shape_summary(d, ["zone", "model"]).iloc[0]
    assert s["level_share_of_squared_error_%"] == pytest.approx(100 * 24 * 25 * 2 / (2 * (12 * 64 + 12 * 4)))


def test_issue_context_uses_only_the_past(hourly_frame):
    issues = pd.date_range("2017-04-05", periods=3, freq="1D")
    ref = issue_context(hourly_frame, "zone_1", issues)
    bad = hourly_frame.copy()
    p = bad.index.get_loc(issues[1])
    bad.iloc[p:, bad.columns.get_loc("zone_1")] = 1e9
    new = issue_context(bad, "zone_1", issues)
    pd.testing.assert_frame_equal(ref.iloc[:2], new.iloc[:2])             # issues 0 and 1 cannot see the corrupted hours
    assert not np.allclose(ref["level_ratio"].iloc[2], new["level_ratio"].iloc[2])
    assert ref["level_ratio"].between(0.5, 1.5).all()


def test_fixed_bins_and_training_only_weather_edges(hourly_frame):
    b = bin_values(pd.Series([0.9, 1.0, 1.2]), [0.95, 1.05], ["lo", "mid", "hi"])
    assert b.tolist() == ["lo", "mid", "hi"]
    e1 = weather_bins_from_training(hourly_frame, train_end="2017-03-31 23:00")
    changed = hourly_frame.copy()
    changed.loc["2017-04-01":, "temperature"] = 99.0                       # data after the training end must not matter
    e2 = weather_bins_from_training(changed, train_end="2017-03-31 23:00")
    assert all(np.allclose(e1[k], e2[k]) for k in e1)


def test_attach_weather_and_grouping(hourly_frame):
    fc = _day(np.full(48, 3.0), issue="2017-04-10")
    edges = weather_bins_from_training(hourly_frame, train_end="2017-03-31 23:00")
    a = attach_weather(fc, hourly_frame, edges)
    assert a["temperature"].notna().all() and set(a["temperature_bin"].dropna().astype(str)) <= {"Q1", "Q2", "Q3", "Q4"}
    g = wape_bias_by(a, ["temperature_bin"])
    assert np.allclose(g["WAPE_%"], 3.0) and np.allclose(g["bias_%"], 3.0)


def test_zone_transfer_arithmetic():
    idx = pd.date_range("2017-04-01", periods=20, freq="1D")
    d = pd.DataFrame({"a": 100.0, "b": 50.0}, index=idx)
    d.loc["2017-04-12":, "a"] = 120.0
    d.loc["2017-04-12":, "b"] = 30.0                                       # a gains 20, b loses 20: the total is unchanged
    d["total"] = d["a"] + d["b"]
    t = zone_transfer_check(d, "a", "2017-04-12", "2017-04-18")
    assert t.loc["a", "change"] == 20 and t.loc["b", "change"] == -20 and t.loc["total", "change"] == 0


def test_episode_labels():
    s = pd.Series(pd.to_datetime(["2017-11-03", "2017-11-15 12:00", "2017-12-01", "2017-10-01"], format="mixed"))
    assert episode_of(s).tolist()[:3] == [
        "1-9 Nov (before the Zone 3 irregular period)", "10-21 Nov (Zone 3 irregular daytime level, Phase 1 section 10.4)", "22 Nov-30 Dec (after)"]
    assert episode_of(s).iloc[3] == "outside test block"


# ------------------------- frozen Phase 2 artefacts -------------------------- #
def test_phase2_artifacts_are_unchanged():
    """Phase 3A must not alter any stored forecast, selection or Phase 2 result table."""
    manifest = json.loads((ROOT / "reports" / "phase3a" / "frozen_artifacts.json").read_text(encoding="utf-8"))["files"]
    assert len(manifest) >= 15
    for rel, expected in manifest.items():
        h = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert h == expected, f"{rel} was modified after Phase 2 was frozen"


def test_selection_is_the_documented_one():
    sel = json.loads((ROOT / "reports" / "phase2" / "selection.json").read_text(encoding="utf-8"))
    assert (sel["best_baseline"], sel["lgbm_primary"], sel["chronos_primary"]) == ("snaive_mean7", "lgbm_S0", "chronos2_C1_ctx8192")
