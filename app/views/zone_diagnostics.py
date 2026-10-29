from __future__ import annotations

import pandas as pd
import streamlit as st
import ui

from moroccan_energy.app_data import ZONE_LABELS, ZONES
from moroccan_energy.diagnostics import TEST_EPISODES
from moroccan_energy.viz import daily_error_fig, event_study_fig, level_shape_fig

NEEDED = ["diag_by_episode", "diag_by_date", "diag_level_shape_summary", "diag_forecast_day_errors", "diag_event_study_nov", "diag_by_level_regime",
          "diag_by_shift_regime", "diag_by_weather", "diag_actual_peak_margin", "diag_zone_comovement", "diag_by_hour"]


def render(data) -> None:
    ui.header("Zone Diagnostics", "Where do the forecast errors come from? Descriptive error analysis of the stored test forecasts (no retraining)")
    if not ui.require_tables(data, NEEDED):
        return
    labels, colors = data.model_labels(), ui.color_map(data)
    p = data.primary
    prim = {p["chronos"]: labels[p["chronos"]], p["lightgbm"]: labels[p["lightgbm"]], p["baseline"]: labels[p["baseline"]]}
    zone = st.selectbox("Zone", ZONES, index=2, format_func=ZONE_LABELS.get, key="zd_zone")
    ui.note("<b>Read with care.</b> The test block (Nov-Dec 2017) was already inspected. Everything below is <b>descriptive</b>: it describes errors that exist; "
            "nothing was retrained or tuned on it, and the explanations marked <i>hypothesis</i> are untested.", "warn")

    # ---- 1. where is the error ------------------------------------------------------------------
    st.subheader("1. Where is the error?")
    ep = data.table("diag_by_episode")
    e = ep[ep["zone"] == zone].copy()
    e["model"] = e["model"].map(labels)
    e["zone"] = e["zone"].map(ZONE_LABELS)
    e["episode"] = e["episode"].str.replace(" (Zone 3 irregular daytime level, Phase 1 section 10.4)", " (irregular period flagged in Phase 1)", regex=False)
    ui.show_table(e.rename(columns={"n": "hours"}), digits=2)
    by_date = data.table("diag_by_date")
    by_date = by_date[by_date["period"] == "test"]
    st.plotly_chart(daily_error_fig(by_date, prim, colors, zone, {"10-21 Nov (irregular level)": ("2017-11-10", "2017-11-21")}), use_container_width=True)
    st.caption("Each target day appears twice in the stored forecasts (as day 1 and day 2 of consecutive issues); the curve pools both.")
    ls = data.table("diag_level_shape_summary")
    st.plotly_chart(level_shape_fig(ls, prim, colors, "test"), use_container_width=True)
    st.caption("Level error = mean forecast minus mean actual over a forecast day; shape error = what remains after removing that daily bias. "
               "A zone dominated by level error is a zone whose *level* is hard to anticipate.")

    # ---- 2. the 19-21 November episode ----------------------------------------------------------
    st.subheader("2. The 19-21 November errors")
    es = data.table("diag_event_study_nov")
    st.plotly_chart(event_study_fig(es, prim, colors, zone), use_container_width=True)
    de = data.table("diag_forecast_day_errors")
    de = de[(de["zone"] == zone) & (de["day"] == 1) & (de["issue_time"] >= "2017-11-17") & (de["issue_time"] <= "2017-11-23")].copy()
    de["model"] = de["model"].map(labels)
    de["issue day"] = pd.to_datetime(de["issue_time"]).dt.strftime("%a %d %b")
    ui.show_table(de[["issue day", "model", "actual_mean", "forecast_mean", "level_err_pct", "shape_rmse"]].rename(
        columns={"actual_mean": "actual daily mean", "forecast_mean": "forecast daily mean", "level_err_pct": "level error %", "shape_rmse": "shape RMSE"}), digits=1)
    st.markdown("**Observation.** The forecasts follow the level the models *saw* (the dotted lines are the means of the previous 24 and 168 hours, known at the issue time). "
                "When the level of the previous days no longer applies, every model inherits that level; the error is mostly in the *level* of the day, not in its hourly shape.  \n"
                "**Hypotheses (not tested).** A change in network configuration or load transfer between zones; a measurement or reporting change; an unusual local event. "
                "The data contain no information that can distinguish these.")
    with st.expander("Did the other zones move at the same time?"):
        co = data.table("diag_zone_comovement")
        ui.show_table(co.rename(columns={"series": "series"}), digits=1)
        st.caption("If a change in Zone 3 were mirrored by Zones 1-2, the total would move much less than Zone 3. Descriptive only: it cannot establish load transfer.")

    # ---- 3. regimes -----------------------------------------------------------------------------
    st.subheader("3. Error by demand regime (observable at the issue time)")
    lr = data.table("diag_by_level_regime")
    lr = lr[(lr["period"] == "test") & (lr["zone"] == zone)].copy()
    lr["model"] = lr["model"].map(labels)
    sr = data.table("diag_by_shift_regime")
    sr = sr[(sr["period"] == "test") & (sr["zone"] == zone)].copy()
    sr["model"] = sr["model"].map(labels)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Last day vs last week level**")
        ui.show_table(lr.drop(columns=["period", "zone"]).rename(columns={"level_regime": "regime", "n": "hours"}), digits=2)
    with c2:
        st.markdown("**Largest day-to-day change in the previous 7 days**")
        ui.show_table(sr.drop(columns=["period", "zone"]).rename(columns={"shift_regime": "regime", "n": "hours"}), digits=2)
    st.caption("Bin edges are fixed in advance (5 % and 10 %) and use only information available at the issue time.")

    # ---- 4. weather -----------------------------------------------------------------------------
    st.subheader("4. Error by weather at the target hour")
    var = st.radio("Variable", ["temperature", "humidity", "general_diffuse_flow"], horizontal=True, key="zd_var")
    wt = data.table("diag_by_weather")
    wt = wt[(wt["period"] == "test") & (wt["zone"] == zone) & (wt["variable"] == var)].copy()
    wt["model"] = wt["model"].map(labels)
    ui.show_table(wt.drop(columns=["period", "zone"]).rename(columns={"n": "hours"}), digits=2)
    st.caption("Bins Q1-Q4 are quartiles of the January-August distribution (training period only). Weather at the target hour is NOT known at the issue time; this is a diagnostic, "
               "and weather is confounded with season and hour of day.")

    # ---- 5. peak hour identifiability ----------------------------------------------------------
    st.subheader("5. Why is the peak *hour* hard to hit in some zones?")
    mg = data.table("diag_actual_peak_margin")
    mg = mg[mg["period"] == "test"].groupby("zone").agg(days=("day", "size"), median_margin_to_2nd_hour_pct=("margin_to_2nd_pct", "median"),
                                                         share_days_2plus_hours_within_1pct=("hours_within_1pct", lambda s: 100 * (s >= 2).mean()),
                                                         median_hours_within_2pct=("hours_within_2pct", "median")).reset_index()
    mg["zone"] = mg["zone"].map(ZONE_LABELS)
    ui.show_table(mg, digits=2)
    tr = data.table("peak_timing_regret")
    tr = tr[(tr["period"] == "test") & (tr["zone"] == zone)].copy()
    tr["model"] = tr["model"].map(labels)
    ui.show_table(tr[["model", "hour_exact_%", "hour_within_1h_%", "mean_regret_%", "p90_regret_%", "share_regret_below_1%"]], digits=2)
    st.caption("When several hours are within 1-2 % of the maximum the hour of the maximum is nearly unidentifiable; the cost of choosing a neighbouring hour (regret) is then small.")
    with st.expander("Hourly error profile"):
        hr = data.table("diag_by_hour")
        hr = hr[(hr["period"] == "test") & (hr["zone"] == zone)].copy()
        hr["model"] = hr["model"].map(labels)
        st.dataframe(hr.pivot_table(index="target_hour", columns="model", values="WAPE_%"), use_container_width=True)
