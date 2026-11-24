"""Application smoke tests: the dashboard starts, every page renders without exception, key controls work, and the
mandatory 'historical backtest, not live' labelling is present. No GPU, no model weights, no network."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from moroccan_energy import viz  # noqa: E402
from moroccan_energy.app_data import (  # noqa: E402
    ZONES, alert_frame, fmt_pct, forecast_slice, history_before, interval_slice, issue_days, load_app_data, metrics_for_forecast, period_of_issue, threshold_for,
    zone_descriptives)

PAGES = ["Overview", "Forecast Explorer", "Peak Analytics", "Model Evaluation", "Zone Diagnostics", "Explainability", "Beyond the Data", "Methodology & Limitations"]
REPLAY_PAGES = [p for p in PAGES if p != "Beyond the Data"]
requires_outputs = pytest.mark.skipif(not (ROOT / "reports" / "phase3a" / "tables" / "audit_structural.csv").exists(), reason="Phase 3A tables not generated")


@pytest.fixture(scope="module")
def data():
    return load_app_data(ROOT)


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(APP), default_timeout=180).run()


# ------------------------------- the app ------------------------------------ #
@requires_outputs
def test_app_starts_without_exception(app):
    assert not app.exception
    assert app.sidebar.radio[0].options == PAGES


@requires_outputs
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_and_is_labelled_historical(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert app.title[0].value == page
    banner = " ".join(m.value for m in app.markdown)
    if page in REPLAY_PAGES:
        assert "Historical backtest - not a live forecast" in banner and "Not evaluated" not in banner
    else:
        assert "Not evaluated - forecast beyond the end of the data. Not a live forecast." in banner
        assert "Historical backtest - not a live forecast" not in banner
    assert "2026" in banner and "unverified" in banner


@requires_outputs
def test_forecast_explorer_controls(app):
    app.sidebar.radio[0].set_value("Forecast Explorer").run()
    app.selectbox(key="fx_zone").set_value("zone_3").run()
    assert not app.exception
    app.radio(key="fx_period").set_value("val").run()
    assert not app.exception and "frozen test block" not in " ".join(m.value for m in app.markdown)
    app.radio(key="fx_period").set_value("test").run()
    assert "frozen test block" in " ".join(m.value for m in app.markdown)
    app.multiselect(key="fx_models").set_value([]).run()
    assert [i.value for i in app.info if "Select at least one model" in i.value]


@requires_outputs
def test_peak_and_evaluation_controls(app):
    app.sidebar.radio[0].set_value("Peak Analytics").run()
    for z in ZONES:
        app.selectbox(key="pk_zone").set_value(z).run()
        assert not app.exception, (z, [e.value for e in app.exception])
    app.radio(key="pk_period").set_value("val").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Model Evaluation").run()
    app.radio(key="ev_period").set_value("val").run()
    assert not app.exception
    app.selectbox(key="ev_pair").select_index(1).run()
    assert not app.exception


@requires_outputs
def test_unavailable_event_scores_are_displayed_as_na_not_zero(app):
    app.sidebar.radio[0].set_value("Peak Analytics").run()
    app.selectbox(key="pk_zone").set_value("zone_3").run()
    app.radio(key="pk_period").set_value("val").run()           # Zone 3 has too few events in validation
    frames = [df.value for df in app.dataframe]
    ev = [f for f in frames if "precision" in f.columns and "status" in f.columns]
    assert ev, "event table not found"
    assert (ev[0]["precision"] == "n/a").any()
    assert not (ev[0]["status"] == "ok").all()


# ------------------------------ data layer ---------------------------------- #
def test_data_layer_selection_and_slices(data):
    assert data.primary == {"baseline": "snaive_mean7", "lightgbm": "lgbm_S0", "chronos": "chronos2_C1_ctx8192"}
    days = issue_days(data, "test")
    assert len(days) == 59 and days[0] == pd.Timestamp("2017-11-01") and days[-1] == pd.Timestamp("2017-12-29")
    issue = days[10]
    fs = forecast_slice(data, "zone_2", issue, list(data.primary.values()))
    assert len(fs) == 48 and fs["target_time"].iloc[0] == issue and fs["h"].tolist() == list(range(1, 49))
    hist = history_before(data, "zone_2", issue, 72)
    assert hist.index.max() == issue - pd.Timedelta("1h") and len(hist) == 72          # only what was known at the issue time
    m = metrics_for_forecast(fs, list(data.primary.values()))
    assert len(m) == 3 and (m["WAPE %"] > 0).all()
    iv = interval_slice(data, "zone_2", issue, f"{data.primary['chronos']}__conformal")
    assert len(iv) == 48 and (iv["lo_95"] <= iv["lo_80"]).all() and (iv["hi_80"] <= iv["hi_95"]).all()
    assert period_of_issue(issue) == "test"


def test_missing_issue_or_model_returns_empty_not_garbage(data):
    assert forecast_slice(data, "zone_1", pd.Timestamp("2018-03-01"), ["lgbm_S0"]).empty            # no data outside the backtest
    assert interval_slice(data, "zone_1", pd.Timestamp("2018-03-01"), "nope").empty
    assert np.isnan(threshold_for(data, "zone_1", pd.Timestamp("2018-03-01"), "rolling28_p95"))
    assert alert_frame(data, "zone_1", pd.Timestamp("2018-03-01"), "nope", "rolling28_p95").empty
    assert fmt_pct(float("nan")) == "n/a" and fmt_pct(0.0) == "0.00"


@requires_outputs
def test_alert_frame_levels_are_consistent(data):
    issue = pd.Timestamp("2017-11-20")
    a = alert_frame(data, "zone_2", issue, f"{data.primary['chronos']}__conformal", "rolling28_p95")
    assert len(a) == 48 and a["threshold"].nunique() == 1
    conf = a[a["level"] == "Confident alert"]
    clear = a[a["level"] == "Clear"]
    assert (conf["lo_80"] >= conf["threshold"]).all() and (clear["hi_80"] < clear["threshold"]).all()


def test_overview_statistics(data):
    d = zone_descriptives(data.hourly)
    assert list(d["zone"]) == ["Zone 1", "Zone 2", "Zone 3"] and (d["peak / mean"] > 1).all()


# -------------------------------- figures ----------------------------------- #
def test_figure_builders_return_plotly_figures(data):
    import plotly.graph_objects as go

    h = data.hourly
    assert isinstance(viz.levels_over_time_fig(h), go.Figure)
    assert isinstance(viz.daily_profile_fig(h, "zone_3"), go.Figure)
    assert isinstance(viz.heatmap_fig(h, "zone_1"), go.Figure)
    issue = pd.Timestamp("2017-11-12")
    models = list(data.primary.values())
    fs = forecast_slice(data, "zone_3", issue, models)
    iv = interval_slice(data, "zone_3", issue, f"{data.primary['chronos']}__conformal")
    fig = viz.forecast_fig(history_before(data, "zone_3", issue), fs, data.model_labels(), {m: "#000000" for m in models}, iv, "x", 20000.0, issue, "zone_3")
    assert len(fig.data) >= 6 and fig.layout.height == 470
    empty = viz.forecast_fig(history_before(data, "zone_3", issue), fs, data.model_labels(), {m: "#000000" for m in models}, None, "", float("nan"), None, "zone_3")
    assert isinstance(empty, go.Figure)


@requires_outputs
def test_explainability_page_controls_and_scope_note(app):
    app.sidebar.radio[0].set_value("Explainability").run()
    for z in ZONES:
        app.selectbox(key="xp_zone").set_value(z).run()
        assert not app.exception, (z, [e.value for e in app.exception])
    text = " ".join(m.value for m in app.markdown)
    assert "no comparable explanation for Chronos-2" in text and "validation" in text


# ------------------------- beyond the data (M8) ----------------------------- #
def test_beyond_data_forecast_is_kept_apart_from_the_replay(data):
    if data.beyond.empty:
        pytest.skip("M8 forecast not generated")
    assert data.forecasts["issue_time"].max() == pd.Timestamp("2017-12-29")             # replay data never contain it
    assert (data.beyond["issue_time"] == pd.Timestamp("2017-12-31")).all()
    assert data.beyond["target_time"].min() > data.hourly.index.max()                    # every target is after the last observation
    assert "y_true" not in data.beyond.columns                                            # nothing to score against
    assert set(data.beyond["zone"]) == set(ZONES) and (data.beyond.groupby(["zone", "model"]).size() == 48).all()


@requires_outputs
def test_beyond_data_page_and_no_leak_into_replay_pages(app):
    app.sidebar.radio[0].set_value("Beyond the Data").run()
    for z in ZONES:
        app.selectbox(key="bd_zone").set_value(z).run()
        assert not app.exception, (z, [e.value for e in app.exception])
    assert any((df.value["observed"] == "n/a").all() for df in app.dataframe if "observed" in df.value.columns)
    for page in REPLAY_PAGES:                                                             # 31 Dec 2017 is never offered as a replay issue day
        app.sidebar.radio[0].set_value(page).run()
        text = " ".join(m.value for m in app.markdown)
        assert not re.search(r"Not evaluated - forecast beyond", text), page
