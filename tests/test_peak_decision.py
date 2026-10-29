import numpy as np
import pandas as pd
import pytest

from moroccan_energy.peak_decision import (
    ALERT_LEVELS, MIN_EVENT_DAYS, MIN_EVENT_HOURS, POLICIES, actual_peak_margin, alert_calibration, alert_level, day_event_metrics,
    day_event_table, event_metrics_from_counts, history_before, hour_event_metrics, hour_event_table, peak_table, threshold_at,
    threshold_table, wilson_interval)


def _hourly(days=60, seed=0, start="2017-03-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="1h")
    base = 100 + 30 * np.sin((idx.hour - 14) / 24 * 2 * np.pi)
    return pd.DataFrame({"z": base + rng.normal(0, 3, len(idx))}, index=idx)


# ------------------------------- thresholds -------------------------------- #
def test_history_excludes_the_issue_hour_and_later():
    s = _hourly()["z"]
    t = pd.Timestamp("2017-03-20")
    h = history_before(s, t)
    assert h.index.max() == t - pd.Timedelta("1h")


@pytest.mark.parametrize("name", list(POLICIES))
def test_threshold_ignores_everything_from_the_issue_time_on(name):
    s = _hourly(days=70)["z"]
    t = pd.Timestamp("2017-04-10")
    ref, n = threshold_at(s, t, POLICIES[name])
    corrupted = s.copy()
    corrupted.loc[corrupted.index >= t] = 1e9
    assert np.isfinite(ref)
    assert threshold_at(corrupted, t, POLICIES[name]) == (ref, n)


def test_rolling_window_length_and_insufficient_history():
    s = _hourly(days=60)["z"]
    pol = POLICIES["rolling28_p95"]
    thr, n = threshold_at(s, pd.Timestamp("2017-04-10"), pol)
    assert n == 28 * 24
    assert thr == pytest.approx(s.loc["2017-03-13":"2017-04-09 23:00"].quantile(0.95))
    early, n_early = threshold_at(s, pd.Timestamp("2017-03-10"), pol)           # only 9 days of history
    assert np.isnan(early) and n_early == 9 * 24
    assert np.isnan(threshold_at(s, pd.Timestamp("2017-03-01"), pol)[0])        # no history at all


def test_threshold_requires_enough_observations_with_gaps():
    s = _hourly(days=60)["z"]
    s.loc["2017-03-15":"2017-03-30"] = np.nan                                   # 16 of the 28 days missing
    assert np.isnan(threshold_at(s, pd.Timestamp("2017-04-10"), POLICIES["rolling28_p95"])[0])


def test_daily_max_policy_uses_complete_days_only():
    s = _hourly(days=60)["z"]
    pol = POLICIES["rolling28_dailymax_p80"]
    thr, n = threshold_at(s, pd.Timestamp("2017-04-10"), pol)
    maxima = s.loc["2017-03-13":"2017-04-09 23:00"].groupby(s.loc["2017-03-13":"2017-04-09 23:00"].index.normalize()).max()
    assert n == 28 and thr == pytest.approx(maxima.quantile(0.8))
    s2 = s.copy()
    s2.loc["2017-04-09 12:00":"2017-04-09 18:00"] = np.nan                       # incomplete day: ignored, not shrunk
    assert threshold_at(s2, pd.Timestamp("2017-04-10"), pol)[1] == 27


def test_expanding_policy_grows_with_history():
    s = _hourly(days=60)["z"]
    pol = POLICIES["expanding_p95"]
    short, n_short = threshold_at(s, pd.Timestamp("2017-03-20"), pol)
    assert n_short == 19 * 24 and np.isnan(short)                              # fewer than 28 days of history: unavailable
    thr, n = threshold_at(s, pd.Timestamp("2017-04-20"), pol)
    assert n == 50 * 24 and thr == pytest.approx(s.loc[:"2017-04-19 23:00"].quantile(0.95))


def test_threshold_table_shape_and_consistency():
    h = _hourly(days=70)
    issues = pd.date_range("2017-04-05", periods=5, freq="1D")
    th = threshold_table(h, ["z"], issues)
    assert set(th["policy"]) == set(POLICIES) and len(th) == 5 * len(POLICIES)
    row = th[(th.policy == "rolling7_p95") & (th.issue_time == issues[2])].iloc[0]
    assert row["threshold"] == pytest.approx(threshold_at(h["z"], issues[2], POLICIES["rolling7_p95"])[0])


# --------------------------------- events ---------------------------------- #
def test_counts_to_metrics_and_unavailability():
    m = event_metrics_from_counts(tp=30, fp=10, fn=20, tn=100, min_events=20)
    assert m["precision"] == pytest.approx(0.75) and m["recall"] == pytest.approx(0.6)
    assert m["F1"] == pytest.approx(2 * 0.75 * 0.6 / 1.35) and m["assessable"] and m["status"] == "ok"
    nothing_predicted = event_metrics_from_counts(tp=0, fp=0, fn=40, tn=100, min_events=20)
    assert np.isnan(nothing_predicted["precision"]) and nothing_predicted["recall"] == 0 and np.isnan(nothing_predicted["F1"])
    assert nothing_predicted["status"].startswith("precision undefined")
    no_event = event_metrics_from_counts(tp=0, fp=5, fn=0, tn=100, min_events=20)
    assert np.isnan(no_event["recall"]) and np.isnan(no_event["precision"]) and not no_event["assessable"]
    assert no_event["status"] == "insufficient events"
    zero_but_defined = event_metrics_from_counts(tp=0, fp=7, fn=30, tn=100, min_events=20)
    assert zero_but_defined["precision"] == 0 and zero_but_defined["recall"] == 0 and zero_but_defined["F1"] == 0   # defined zero stays zero


def test_insufficient_events_withhold_scores_but_keep_counts():
    m = event_metrics_from_counts(tp=5, fp=1, fn=5, tn=200, min_events=MIN_EVENT_HOURS)
    assert not m["assessable"] and np.isnan(m["precision"]) and np.isnan(m["recall"]) and np.isnan(m["F1"])
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (5, 1, 5, 200)


def _fc(y, f, zone="z", model="m", period="test", issue="2017-04-10"):
    t0 = pd.Timestamp(issue)
    h = np.arange(1, 49)
    return pd.DataFrame({"zone": zone, "model": model, "period": period, "issue_time": t0, "h": h, "target_time": t0 + pd.to_timedelta(h - 1, unit="h"),
                         "y_true": y, "y_pred": f})


def test_hour_events_use_the_threshold_of_each_issue_and_skip_missing_thresholds():
    y = np.r_[np.full(40, 10.0), np.full(8, 50.0)]
    f = np.r_[np.full(36, 10.0), np.full(12, 50.0)]
    a, b = _fc(y, f, issue="2017-04-10"), _fc(y, f, issue="2017-04-11")
    fc = pd.concat([a, b])
    th = pd.DataFrame({"zone": "z", "issue_time": [pd.Timestamp("2017-04-10"), pd.Timestamp("2017-04-11")], "policy": "p",
                       "threshold": [30.0, np.nan]})
    ev = hour_event_table(fc, th, policies=["p"])
    m = hour_event_metrics(ev, ["policy", "model"]).iloc[0]
    assert m["hours_evaluated"] == 48 and m["rows_without_threshold"] == 48          # second issue has no threshold
    assert (m["TP"], m["FP"], m["FN"]) == (8, 4, 0)


def test_day_events_count_only_complete_days():
    fc = pd.concat([_fc(np.r_[np.full(24, 10.0), np.full(24, 60.0)], np.r_[np.full(24, 10.0), np.full(24, 55.0)], issue="2017-04-10")])
    th = pd.DataFrame({"zone": "z", "issue_time": [pd.Timestamp("2017-04-10")], "policy": "rolling28_dailymax_p80", "threshold": [50.0]})
    ev = day_event_table(fc, th)
    assert len(ev) == 2 and ev.loc[ev.day == 2, "actual_max"].iloc[0] == 60.0
    m = day_event_metrics(ev, ["model"]).iloc[0]
    assert m["TP"] == 1 and m["TN"] == 1 and not m["assessable"] and np.isnan(m["recall"])        # 1 event < MIN_EVENT_DAYS
    assert MIN_EVENT_DAYS > 1


# ---------------------------- peaks and regret ------------------------------ #
def test_peak_table_regret_and_margin():
    y = np.full(48, 100.0); y[19] = 150.0; y[20] = 149.0              # hour 19 true peak, hour 20 almost tied
    f = np.full(48, 100.0); f[20] = 148.0                              # forecast peak one hour late
    pk = peak_table(_fc(y, f)).set_index("day")
    assert pk.loc[1, "hour_err"] == 1 and pk.loc[1, "peak_err"] == -2
    assert pk.loc[1, "regret_pct"] == pytest.approx(100 * (150 - 149) / 150)
    h = pd.DataFrame({"z": np.r_[np.full(19, 100.0), 150.0, 149.0, np.full(3, 100.0)]}, index=pd.date_range("2017-04-10", periods=24, freq="1h"))
    mg = actual_peak_margin(h, "z", pd.DatetimeIndex(["2017-04-10"])).iloc[0]
    assert mg["margin_to_2nd_pct"] == pytest.approx(100 / 150) and mg["hours_within_1pct"] == 2 and mg["peak_hour"] == 19


# ------------------------------ alert levels -------------------------------- #
def test_alert_levels_from_the_interval():
    lo = pd.Series([60.0, 40.0, 10.0, np.nan, 55.0])
    hi = pd.Series([80.0, 70.0, 45.0, 90.0, 90.0])
    thr = pd.Series([50.0, 50.0, 50.0, 50.0, np.nan])
    lvl = alert_level(lo, hi, thr)
    assert lvl.iloc[:3].tolist() == ["Confident alert", "Watch", "Clear"]
    assert lvl.iloc[3:].isna().all()                                    # missing interval or threshold: no level, not 'Clear'
    assert list(lvl.cat.categories) == ALERT_LEVELS


def test_alert_boundary_values():
    lvl = alert_level(pd.Series([50.0, 30.0]), pd.Series([60.0, 50.0]), pd.Series([50.0, 50.0]))
    assert lvl.tolist() == ["Confident alert", "Watch"]                 # lo == thr counts as confident; hi == thr is not 'clear'


def test_alert_calibration_counts_and_empty_levels():
    ev = pd.DataFrame({"model": "m", "y_true": [60.0, 55.0, 30.0, 52.0, 20.0], "threshold": 50.0,
                       "lo_80": [55.0, 52.0, 45.0, 45.0, 10.0], "hi_80": [70.0, 60.0, 60.0, 60.0, 40.0]})
    t = alert_calibration(ev, ["model"]).set_index("alert_level")
    assert t.loc["Confident alert", "n_hours"] == 2 and t.loc["Confident alert", "high_load_hours"] == 2
    assert t.loc["Watch", "n_hours"] == 2 and t.loc["Watch", "event_rate_%"] == pytest.approx(50.0)
    assert t.loc["Clear", "n_hours"] == 1 and t.loc["Clear", "high_load_hours"] == 0
    none = alert_calibration(ev.assign(lo_80=np.nan), ["model"])
    assert (none["n_hours"] == 0).all() and none["event_rate_%"].isna().all()   # unavailable, not 0 %


def test_wilson_interval():
    lo, hi = wilson_interval(8, 10)
    assert 0.44 < lo < 0.5 and 0.9 < hi < 0.97
    assert wilson_interval(0, 20)[0] == 0 and np.isnan(wilson_interval(0, 0)[0])
