import numpy as np
import pandas as pd
import pytest

from moroccan_energy.backtest import eval_rows, make_blocks, run_baselines, run_lgbm, training_rows
from moroccan_energy.features import build_feature_table
from moroccan_energy.intervals import rolling_conformal
from moroccan_energy.metrics import (
    daily_peak_table, day_block_bootstrap, high_load_hit_metrics, horizon_bucket, interval_metrics, interval_score,
    mae, paired_day_bootstrap, peak_metrics, pinball_loss, rmse, wape)
from moroccan_energy.models import LGBMConfig

FAST = {"n_estimators": 30, "num_leaves": 7, "min_child_samples": 20, "learning_rate": 0.1}


# ------------------------------- metrics -------------------------------- #
def test_point_metrics_known_values():
    y, f = np.array([100.0, 200.0, 300.0]), np.array([110.0, 180.0, 330.0])
    assert mae(y, f) == pytest.approx(20.0)
    assert rmse(y, f) == pytest.approx(np.sqrt((100 + 400 + 900) / 3))
    assert wape(y, f) == pytest.approx(60 / 600)


def test_horizon_buckets():
    assert horizon_bucket([1, 6, 7, 24, 25, 48]).tolist() == ["1-6", "1-6", "7-24", "7-24", "25-48", "25-48"]


def _frame(y_true, y_pred, start="2017-05-01 00:00"):
    t0 = pd.Timestamp(start)
    h = np.arange(1, 49)
    return pd.DataFrame({"zone": "zone_1", "model": "m", "issue_time": t0, "h": h,
                         "target_time": t0 + pd.to_timedelta(h - 1, unit="h"), "y_true": y_true, "y_pred": y_pred})


def test_daily_peak_errors():
    y = np.full(48, 100.0); y[20] = 150.0; y[30] = 180.0          # true peaks: day 1 at hour 20, day 2 at hour 6
    f = np.full(48, 100.0); f[19] = 140.0; f[30] = 200.0          # predicted: day 1 at hour 19 (1 h early), day 2 at hour 6
    pk = daily_peak_table(_frame(y, f)).set_index("day")
    assert pk.loc[1, "peak_err"] == -10 and pk.loc[1, "hour_err"] == -1
    assert pk.loc[2, "peak_err"] == 20 and pk.loc[2, "hour_err"] == 0
    pm = peak_metrics(_frame(y, f)).iloc[0]
    assert pm["peak_MAE"] == 15 and pm["peak_hour_within_1h_%"] == 100 and pm["peak_hour_exact_%"] == 50


def test_interval_score_and_pinball():
    y = np.array([10.0, 20.0, 30.0])
    # explicit: widths 10,10,10 ; penalties: y=20 below lo=25 -> (2/0.2)*5 = 50 ; y=30 inside -> 0 ; y=10 inside -> 0
    assert interval_score(y, np.array([5.0, 25.0, 25.0]), np.array([15.0, 35.0, 35.0]), alpha=0.2) == pytest.approx((10 + 10 + 10 + 50) / 3)
    assert pinball_loss(np.array([10.0]), np.array([8.0]), 0.9) == pytest.approx(1.8)
    assert pinball_loss(np.array([10.0]), np.array([12.0]), 0.9) == pytest.approx(0.2)


def test_interval_coverage():
    d = _frame(np.arange(48.0), np.arange(48.0))
    d["lo_80"], d["hi_80"] = d["y_true"] - 1, d["y_true"] + 1
    d.loc[:11, "hi_80"] = d.loc[:11, "y_true"] - 0.5      # first 12 rows miss
    m = interval_metrics(d, 80, ["zone", "model"]).iloc[0]
    assert m["coverage_80_%"] == pytest.approx(75.0)


def test_high_load_detection():
    d = _frame(np.r_[np.full(40, 10.0), np.full(8, 50.0)], np.r_[np.full(36, 10.0), np.full(4, 50.0), np.full(8, 50.0)])
    r = high_load_hit_metrics(d, {"zone_1": 40.0}).iloc[0]
    assert r["precision"] == pytest.approx(8 / 12) and r["recall"] == 1.0


def test_bootstrap_is_reproducible_and_brackets_the_estimate():
    rng = np.random.default_rng(0)
    parts = [_frame(100 + rng.normal(0, 5, 48), 100 + rng.normal(0, 8, 48), start=f"2017-05-{i + 1:02d} 00:00") for i in range(30)]
    df = pd.concat(parts, ignore_index=True)
    a = day_block_bootstrap(df, wape, n_boot=200, seed=3)
    assert a == day_block_bootstrap(df, wape, n_boot=200, seed=3)
    assert a[1] <= a[0] <= a[2]
    better = df.assign(model="b", y_pred=df["y_true"] + 1.0)
    diff, lo, hi, share = paired_day_bootstrap(better, df, n_boot=200, seed=1)
    assert diff < 0 and hi < 0 and share > 0.95


# ------------------------------ backtesting ----------------------------- #
def test_blocks_cover_issue_days_once():
    b = make_blocks("v", "2017-09-01", "2017-10-30", 7)
    days = pd.DatetimeIndex(np.concatenate([x.issues.values for x in b]))
    assert len(days) == 60 and days.is_unique and days.is_monotonic_increasing
    assert all(x.refit_time == x.issues[0] for x in b)


def test_training_rows_are_strictly_before_refit_and_eval_rows_are_the_block(hourly_frame):
    tab = build_feature_table(hourly_frame, "zone_1")
    b = make_blocks("v", "2017-04-10", "2017-04-23", 7)[1]
    tr = training_rows(tab, b.refit_time)
    assert tr["target_time"].max() < b.refit_time
    ev = eval_rows(tab, b.issues)
    assert set(ev["issue_time"].unique()) == set(b.issues)
    assert ev["target_time"].min() >= b.refit_time


def test_forecasts_do_not_depend_on_data_after_the_refit_time(hourly_frame):
    """End-to-end leakage test: replace every observation from the issue time on by garbage; forecasts must not change."""
    cfg = LGBMConfig(scenario="S1", relative_target=True, train_stride=6, params=FAST, n_jobs=2)
    blocks = make_blocks("t", "2017-04-12", "2017-04-12", 7)
    ref = run_lgbm(build_feature_table(hourly_frame, "zone_1"), cfg, blocks)
    corrupt = hourly_frame.copy()
    p = corrupt.index.get_loc(pd.Timestamp("2017-04-12 00:00"))
    rng = np.random.default_rng(5)
    for c in ("zone_1", "zone_2", "zone_3", "temperature", "humidity"):
        corrupt.iloc[p:, corrupt.columns.get_loc(c)] = rng.uniform(1e5, 2e5, len(corrupt) - p)
    new = run_lgbm(build_feature_table(corrupt, "zone_1"), cfg, blocks)
    np.testing.assert_allclose(ref["y_pred"].to_numpy(), new["y_pred"].to_numpy(), rtol=1e-9)
    assert not np.allclose(ref["y_true"].to_numpy(), new["y_true"].to_numpy())  # only the realised values differ


def test_lgbm_learns_the_synthetic_daily_cycle(hourly_frame):
    cfg = LGBMConfig(scenario="S0", train_stride=3, params={**FAST, "n_estimators": 80}, n_jobs=2)
    tab = build_feature_table(hourly_frame, "zone_1")
    fc = run_lgbm(tab, cfg, make_blocks("t", "2017-04-15", "2017-04-25", 7))
    assert wape(fc["y_true"].to_numpy(), fc["y_pred"].to_numpy()) < 0.05
    assert fc.groupby("issue_time").size().eq(48).all()


def test_baselines_have_expected_columns(hourly_frame):
    tab = build_feature_table(hourly_frame, "zone_1")
    b = run_baselines(tab, pd.date_range("2017-04-10", periods=3, freq="1D"))
    assert set(b["model"]) == {"snaive_24", "snaive_168", "snaive_mean7"}
    assert len(b) == 3 * 3 * 48


# ------------------------------- intervals ------------------------------- #
def _synthetic_forecasts(n_days=120, sigma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n_days):
        t0 = pd.Timestamp("2017-01-01") + pd.Timedelta(days=i)
        yhat = 100 + 20 * np.sin(np.arange(48) / 24 * 2 * np.pi)
        parts.append(_frame(yhat * (1 + rng.normal(0, sigma, 48)), yhat, start=str(t0)))
    return pd.concat(parts, ignore_index=True)


def test_rolling_conformal_reaches_nominal_coverage():
    d = rolling_conformal(_synthetic_forecasts(), levels=(80, 95)).dropna(subset=["lo_80"])
    assert len(d) > 48 * 60
    cov80 = ((d["y_true"] >= d["lo_80"]) & (d["y_true"] <= d["hi_80"])).mean()
    cov95 = ((d["y_true"] >= d["lo_95"]) & (d["y_true"] <= d["hi_95"])).mean()
    assert 0.77 < cov80 < 0.86 and 0.93 < cov95 < 0.985


def test_rolling_conformal_uses_only_forecasts_that_are_fully_observed():
    """Intervals for issue t must not change if the outcomes of everything issued after t-48h are corrupted."""
    fc = _synthetic_forecasts()
    t = pd.Timestamp("2017-03-20")
    ref = rolling_conformal(fc)
    bad = fc.copy()
    mask = (bad["issue_time"] > t - pd.Timedelta(hours=48)) & (bad["issue_time"] != t)
    bad.loc[mask, "y_true"] *= 10
    new = rolling_conformal(bad)
    cols = ["lo_80", "hi_80", "lo_95", "hi_95"]
    a, b = ref[ref["issue_time"] == t][cols].to_numpy(), new[new["issue_time"] == t][cols].to_numpy()
    np.testing.assert_allclose(a, b)
    assert not np.isnan(a).any()


def test_conformal_leaves_early_issues_without_intervals():
    fc = rolling_conformal(_synthetic_forecasts(n_days=20))
    assert fc[fc["issue_time"] < "2017-01-09"]["lo_80"].isna().all()
