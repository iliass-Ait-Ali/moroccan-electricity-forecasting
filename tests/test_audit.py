import functools

import numpy as np
import pandas as pd
import pytest

from moroccan_energy.audit import (
    RecordingPipeline, chronos_input_audit, compare_models, conformal_calibration_windows, conformal_outcome_masking_audit,
    coverage_block_bootstrap, daily_error_table, diebold_mariano, effective_sample_size, error_dependence, feature_truncation_audit,
    model_wape_ci, moving_block_indices, newey_west_variance_of_mean, non_overlapping_views, overlap_structure, period_of,
    stationary_bootstrap_indices, structural_checks, wape_difference_bootstrap)
from moroccan_energy.intervals import rolling_conformal


def _forecast_frame(hourly: pd.DataFrame, zone="zone_1", model="m", first="2017-04-10", days=20, noise=0.04, seed=0) -> pd.DataFrame:
    """Overlapping 48-step forecasts issued daily at 00:00 on top of the synthetic hourly frame."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in pd.date_range(first, periods=days, freq="1D"):
        tt = pd.date_range(t, periods=48, freq="1h")
        y = hourly[zone].reindex(tt).to_numpy()
        rows.append(pd.DataFrame({"zone": zone, "model": model, "issue_time": t, "h": np.arange(1, 49), "target_time": tt, "y_true": y,
                                  "y_pred": y * (1 + rng.normal(0, noise, 48))}))
    out = pd.concat(rows, ignore_index=True)
    out["period"] = "test"
    return out


# ----------------------------- structural checks --------------------------- #
def test_structural_checks_pass_on_consistent_forecasts(hourly_frame):
    fc = _forecast_frame(hourly_frame)
    res = structural_checks(fc, hourly_frame)
    assert all(c.passed for c in res), [c for c in res if not c.passed]


def test_structural_checks_catch_corruption(hourly_frame):
    fc = _forecast_frame(hourly_frame)
    bad = fc.copy()
    bad.loc[5, "target_time"] += pd.Timedelta("1h")                       # wrong timing
    bad.loc[10, "y_true"] += 1000.0                                       # truth different from the data
    bad = pd.concat([bad, bad.iloc[[3]]], ignore_index=True)              # duplicated key
    failed = {c.name for c in structural_checks(bad, hourly_frame) if not c.passed}
    assert "target_time = issue_time + (step - 1) h" in failed
    assert "y_true equals the hourly data at target_time" in failed
    assert "unique (zone, model, issue, step)" in failed


def test_overlap_structure_every_interior_target_hour_is_forecast_twice(hourly_frame):
    fc = _forecast_frame(hourly_frame, days=10)
    o = overlap_structure(fc, "m", "zone_1", "test")
    assert o["max_multiplicity"] == 2
    assert o["unique_target_hours"] == 10 * 24 + 24
    assert o["target_hours_forecast_once"] == 48  # first day's day-1 hours... and last day's day-2 hours
    views = non_overlapping_views(fc)
    for name in views:
        if name.startswith("day"):
            assert views[name].groupby("target_time").size().max() == 1


def test_period_labels():
    s = pd.Series(pd.to_datetime(["2017-06-01", "2017-08-30", "2017-09-01", "2017-10-30", "2017-11-01", "2017-12-29"]))
    assert period_of(s).tolist() == ["warmup", "warmup", "val", "val", "test", "test"]


# ------------------------- chronological availability ---------------------- #
def test_feature_truncation_audit_passes_for_the_real_feature_builder(hourly_frame):
    issues = pd.date_range("2017-03-20", periods=6, freq="1D")
    res = feature_truncation_audit(hourly_frame, ["zone_1", "zone_3"], issues)
    assert res["passed"].all() and (res["rows_with_changed_features"] == 0).all()


@pytest.mark.parametrize("mode", ["C0", "C1", "C2"])
def test_chronos_inputs_are_chronological_and_calendar_only(hourly_frame, mode):
    issues = pd.date_range("2017-04-05", periods=4, freq="1D")
    res = chronos_input_audit(hourly_frame, "zone_2", issues, mode=mode, context_hours=480)
    assert res["context_never_reaches_issue_time"] and res["last_context_hour_is_issue_minus_1h"]
    if mode != "C0":
        assert res["future_window_starts_at_issue"] and res["future_window_hours"] == 48
        assert res["future_covariates_are_calendar_only"] and res["observed_weather_absent_from_future"]
    if mode == "C2":
        pipe = RecordingPipeline()
        from moroccan_energy.chronos_model import chronos_forecasts
        chronos_forecasts(pipe, hourly_frame, "zone_2", issues, mode="C2", context_hours=480)
        assert {"temperature", "humidity"} <= set(pipe.context.columns) and not ({"temperature", "humidity"} & set(pipe.future.columns))


def test_chronos_context_ignores_data_after_the_issue(hourly_frame):
    """The recorded Chronos input must be identical when everything from the issue time on is corrupted."""
    from moroccan_energy.chronos_model import chronos_forecasts
    issue = pd.DatetimeIndex([pd.Timestamp("2017-04-12")])
    bad = hourly_frame.copy()
    p = bad.index.get_loc(issue[0])
    bad.iloc[p:, [bad.columns.get_loc(c) for c in ("zone_1", "temperature", "humidity")]] = 9e9
    a, b = RecordingPipeline(), RecordingPipeline()
    chronos_forecasts(a, hourly_frame, "zone_1", issue, mode="C2", context_hours=300)
    chronos_forecasts(b, bad, "zone_1", issue, mode="C2", context_hours=300)
    pd.testing.assert_frame_equal(a.context, b.context)
    pd.testing.assert_frame_equal(a.future, b.future)


def _conformal_input(days=70, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(days):
        t0 = pd.Timestamp("2017-01-01") + pd.Timedelta(days=i)
        yhat = 100 + 20 * np.sin(np.arange(48) / 24 * 2 * np.pi)
        tt = pd.date_range(t0, periods=48, freq="1h")
        parts.append(pd.DataFrame({"zone": "z", "model": "m", "issue_time": t0, "h": np.arange(1, 49), "target_time": tt,
                                   "y_true": yhat * (1 + rng.normal(0, 0.05, 48)), "y_pred": yhat}))
    return pd.concat(parts, ignore_index=True)


def test_conformal_audit_passes_for_the_implementation_and_detects_a_leaky_one():
    fc = _conformal_input()
    checks = [pd.Timestamp("2017-02-20"), pd.Timestamp("2017-03-05")]
    ok = conformal_outcome_masking_audit(fc, checks)
    assert ok["identical"].all() and (ok["n_interval_rows"] > 0).all()
    leaky = functools.partial(rolling_conformal, lag_hours=0)   # would use outcomes that are not yet observed
    bad = conformal_outcome_masking_audit(fc, checks, conformal_fn=leaky)
    assert not bad["identical"].any()


def test_conformal_calibration_windows_respect_the_outcome_availability_rule():
    issues = pd.date_range("2017-01-01", periods=60, freq="1D")
    w = conformal_calibration_windows(issues, lag_hours=48)
    assert w["available_at_issue"].all()
    assert (w["latest_outcome_hour_used"] + pd.Timedelta("1h") <= w["issue_time"]).where(w["n_calibration_issues"] > 0, True).all()
    early = conformal_calibration_windows(issues, lag_hours=24)       # a 24 h lag would use outcomes still unobserved
    assert not early["available_at_issue"].all()


# ------------------------------- dependence -------------------------------- #
def test_error_dependence_reports_strong_overlap_correlation(hourly_frame):
    # a persistent level error makes the two forecasts of the same hour agree
    fc = _forecast_frame(hourly_frame, days=15, noise=0.0)
    fc["y_pred"] = fc["y_true"] * 1.05
    r = error_dependence(fc, "m", "zone_1", "test")
    assert r["n_shared_target_hours"] > 0
    assert r["corr_same_target_hours_day2_vs_day1"] > 0.99 or np.isnan(r["corr_same_target_hours_day2_vs_day1"])


def test_effective_sample_size_shrinks_with_autocorrelation_and_is_capped():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=400)
    ar = np.zeros(400)
    for i in range(1, 400):
        ar[i] = 0.8 * ar[i - 1] + rng.normal()
    assert effective_sample_size(iid) > 0.6 * 400
    assert effective_sample_size(ar) < 0.3 * 400
    alt = np.tile([1.0, -1.0], 200) + rng.normal(0, 0.01, 400)      # negative autocorrelation
    assert effective_sample_size(alt) <= 400


def test_block_indices_are_valid_and_reproducible():
    rng = np.random.default_rng(1)
    ix = moving_block_indices(50, 7, rng)
    assert len(ix) == 50 and ix.min() >= 0 and ix.max() < 50
    assert (np.diff(ix[:7]) == 1).all()                              # first block is made of consecutive days
    a = moving_block_indices(50, 7, np.random.default_rng(3))
    b = moving_block_indices(50, 7, np.random.default_rng(3))
    assert (a == b).all()
    st = stationary_bootstrap_indices(50, 7, np.random.default_rng(2))
    assert len(st) == 50 and st.min() >= 0 and st.max() < 50
    assert moving_block_indices(5, 99, np.random.default_rng(0)).tolist() == list(range(5))   # block longer than series


def test_newey_west_reduces_to_the_iid_variance_at_lag_zero():
    d = np.random.default_rng(0).normal(size=300)
    assert newey_west_variance_of_mean(d, 0) == pytest.approx(d.var() / len(d))
    ar = np.zeros(300)
    r = np.random.default_rng(1)
    for i in range(1, 300):
        ar[i] = 0.7 * ar[i - 1] + r.normal()
    assert newey_west_variance_of_mean(ar, 7) > 1.5 * newey_west_variance_of_mean(ar, 0)


def test_diebold_mariano_detects_a_shift_and_accepts_noise():
    rng = np.random.default_rng(0)
    _, p_noise = diebold_mariano(rng.normal(0, 1, 80), lag=3)
    stat, p_shift = diebold_mariano(rng.normal(0.8, 1, 80), lag=3)
    assert p_noise > 0.05 and p_shift < 0.01 and stat > 0
    assert np.isnan(diebold_mariano(np.zeros(30))[0])                # no variance: undefined, not significant


def test_wape_difference_bootstrap_basic_properties():
    rng = np.random.default_rng(0)
    den = np.full((60, 1), 1000.0)
    a = 50 + rng.normal(0, 5, (60, 1))
    same = wape_difference_bootstrap(a, a, den, "mbb", 7, n_boot=300)
    assert same["diff_pp"] == 0 and not same["excludes_zero"]
    better = wape_difference_bootstrap(a + 20, a, den, "mbb", 7, n_boot=300)
    assert better["diff_pp"] == pytest.approx(2.0) and better["excludes_zero"] and better["ci_low_pp"] > 0
    assert wape_difference_bootstrap(a, a + 20, den, "stationary", 7, n_boot=300)["ci_high_pp"] < 0


def test_block_bootstrap_widens_for_autocorrelated_loss_differences():
    """With persistent differentials the i.i.d. day bootstrap is too narrow; blocks widen it."""
    rng = np.random.default_rng(4)
    n = 120
    d = np.zeros(n)
    for i in range(1, n):
        d[i] = 0.85 * d[i - 1] + rng.normal(0, 1)
    den = np.full((n, 1), 1000.0)
    nb = np.full((n, 1), 100.0)
    na = nb + 10 * d.reshape(-1, 1)
    w = lambda blk: (lambda r: r["ci_high_pp"] - r["ci_low_pp"])(wape_difference_bootstrap(na, nb, den, "mbb", blk, n_boot=800, seed=1))  # noqa: E731
    assert w(12) > 1.3 * w(1)


def test_compare_models_table_structure(hourly_frame):
    a = _forecast_frame(hourly_frame, model="a", noise=0.02, days=25, seed=1)
    b = _forecast_frame(hourly_frame, model="b", noise=0.06, days=25, seed=2)
    fc = pd.concat([a, b])
    res = compare_models(fc, "a", "b", ["zone_1"], "test", n_boot=200)
    assert set(res["unit"]) == {"zone_1", "mean of zones"}
    assert {"iid issue days (Phase 2)", "moving block, 7 days", "stationary, mean 7 days", "Diebold-Mariano, NW lag 7"} <= set(res["method"])
    assert (res.loc[res["method"].str.startswith("iid"), "diff_pp"] < 0).all()      # a is better
    assert daily_error_table(fc, ["a", "b"], "zone_1", "test").shape[0] == 25


def test_model_wape_ci_brackets_the_point_estimate(hourly_frame):
    fc = _forecast_frame(hourly_frame, days=25)
    r = model_wape_ci(fc, "m", ["zone_1"], "test", n_boot=300)
    assert (r["ci_low_%"] <= r["WAPE_%"]).all() and (r["WAPE_%"] <= r["ci_high_%"]).all()


def test_coverage_bootstrap_handles_missing_intervals():
    d = pd.DataFrame({"issue_time": pd.date_range("2017-01-01", periods=10, freq="1D").repeat(4), "y_true": 1.0})
    empty = coverage_block_bootstrap(d.assign(lo_80=np.nan, hi_80=np.nan), 80)
    assert np.isnan(empty["coverage_%"]) and empty["n_rows"] == 0                  # unavailable, not 0 %
    half = d.assign(lo_80=0.0, hi_80=2.0)
    half.loc[::2, "hi_80"] = 0.5                                                     # every second row misses
    r = coverage_block_bootstrap(half, 80, n_boot=200)
    assert r["coverage_%"] == pytest.approx(50.0) and r["ci_low_%"] <= 50 <= r["ci_high_%"]
    part = half.copy()
    part.loc[:19, ["lo_80", "hi_80"]] = np.nan                                       # rows without interval are not counted as misses
    assert coverage_block_bootstrap(part, 80, n_boot=100)["n_rows"] == 20
