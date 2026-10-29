from __future__ import annotations

import pandas as pd
import streamlit as st
import ui

from moroccan_energy.app_data import PERIOD_LABELS, ZONE_LABELS, ZONES, alert_frame, issue_days
from moroccan_energy.peak_decision import HOURLY_POLICIES, POLICIES
from moroccan_energy.viz import alert_bars_fig, daily_peak_fig, peak_hour_fig, thresholds_fig

NEEDED = ["peak_thresholds", "peak_hour_events", "peak_day_events", "peak_timing_regret", "peak_alert_calibration", "peak_policy_definitions", "diag_peak_table"]


def render(data) -> None:
    ui.header("Peak Analytics", "Rolling, causal alert thresholds; peak magnitude and timing; event detection; uncertainty-aware alert levels")
    if not ui.require_tables(data, NEEDED):
        return
    labels, colors = data.model_labels(), ui.color_map(data)
    p = data.primary
    prim = {p["chronos"]: labels[p["chronos"]], p["lightgbm"]: labels[p["lightgbm"]], p["baseline"]: labels[p["baseline"]]}

    c1, c2 = st.columns(2)
    zone = c1.selectbox("Zone", ZONES, format_func=ZONE_LABELS.get, key="pk_zone")
    period = c2.radio("Backtest block", ["val", "test"], index=1, format_func=PERIOD_LABELS.get, horizontal=True, key="pk_period")
    ui.note("<b>No policy was chosen on the test results.</b> The two primary policies (marked below) were fixed in "
            "<code>reports/phase3a/peak_policy_preregistration.md</code> before any alert metric was computed; the others are sensitivity checks. "
            "Everything on this page is descriptive.")

    t1, t2, t3, t4 = st.tabs(["Rolling thresholds", "Peak magnitude & timing", "High-load event detection", "Uncertainty-aware alerts"])

    with t1:
        defs = data.table("peak_policy_definitions")
        th = data.table("peak_thresholds")
        pol_labels = {r.policy: f"{r.policy}{' (primary)' if r.primary_for == r.primary_for and r.primary_for else ''}" for r in defs.itertuples()}
        st.plotly_chart(thresholds_fig(th, data.hourly, zone, pol_labels), use_container_width=True)
        st.markdown("A threshold at issue time *t* uses only hourly observations **before** *t*. The **expanding** policy (the Phase 2 style, one percentile of everything seen so far) "
                    "follows the seasonal level badly: in Nov-Dec it stays near the summer value for Zones 1 and 3, so almost nothing exceeds it. Rolling windows track the level; "
                    "the 7-day window is the most adaptive and the noisiest.")
        d = defs.rename(columns={"min_fraction_of_expected_obs": "min. fraction of data required"})
        d["primary_for"] = d["primary_for"].fillna("-")
        ui.show_table(d, digits=2)
        with st.expander("Hours at or above each policy's threshold, by month (actual load)"):
            ex = data.table("peak_policy_monthly_exceedances")
            ex = ex[ex["zone"] == zone].pivot_table(index="month", columns="policy", values="hours_above", aggfunc="sum")
            st.dataframe(ex, use_container_width=True)
            st.caption("Months or days without enough history before the issue time have no threshold and are not counted.")

    with t2:
        pt = data.table("diag_peak_table")
        pt = pt.assign(issue_time=pd.to_datetime(pt["issue_time"]))
        pt = pt[pt["period"] == period]
        thd = data.table("peak_thresholds").assign(issue_time=lambda d: pd.to_datetime(d["issue_time"]))
        thd = thd[(thd["policy"] == "rolling28_dailymax_p80") & (thd["issue_time"] >= pt["issue_time"].min()) & (thd["issue_time"] <= pt["issue_time"].max())]
        st.plotly_chart(daily_peak_fig(pt, thd, prim, colors, zone, "rolling 28-day P80 of daily maxima (primary peak-day policy)"), use_container_width=True)
        s = data.table("peak_timing_regret")
        s = s[(s["period"] == period) & (s["zone"] == zone)].copy()
        s["model"] = s["model"].map(labels)
        ui.show_table(s.drop(columns=["period", "zone"]), digits=2)
        st.caption("*Regret* = how much lower the actual load is at the hour a model calls its peak than at the true peak hour, in % of the true peak. "
                   "When the evening plateau is flat (several hours within 1-2 % of the maximum) the **hour** of the maximum is hard to identify, but acting on a wrong hour costs little.")
        st.plotly_chart(peak_hour_fig(pt, prim, colors, zone), use_container_width=True)

    with t3:
        pol = st.selectbox("Threshold policy", HOURLY_POLICIES, index=HOURLY_POLICIES.index("rolling28_p95"),
                           format_func=lambda x: f"{x} (primary)" if POLICIES[x].primary_for else x, key="pk_policy")
        ev = data.table("peak_hour_events")
        ev = ev[(ev["period"] == period) & (ev["zone"] == zone) & (ev["policy"] == pol)].copy()
        ev["model"] = ev["model"].map(labels)
        cols = ["model", "hours_evaluated", "actual_events", "predicted_events", "TP", "FP", "FN", "precision", "recall", "F1", "status"]
        ui.show_table(ev[cols], digits=3)
        if (ev["status"] != "ok").any():
            ui.note("<b>n/a means unavailable, not zero.</b> Precision is undefined when a model predicts no event; recall is undefined when no event happened; scores are withheld "
                    "when fewer than 20 actual high-load hours exist. Counts are always shown.", "warn")
        st.markdown("**Peak-day detection** (is the day's maximum above the rolling 28-day P80 of daily maxima?). Each target day is forecast twice (as day 1 and day 2), so counts are per forecast day.")
        dv = data.table("peak_day_events")
        dv = dv[(dv["period"] == period) & (dv["zone"] == zone)].copy()
        dv["model"] = dv["model"].map(labels)
        ui.show_table(dv[["model", "days_evaluated", "actual_events", "predicted_events", "TP", "FP", "FN", "precision", "recall", "F1", "status"]], digits=3)

    with t4:
        st.markdown("The 80 % prediction interval turns a point forecast into three alert levels against the rolling threshold: "
                    "**Confident alert** (interval lower bound above the threshold), **Watch** (the interval straddles it) and **Clear** (upper bound below it).")
        c3, c4, c5 = st.columns([1.2, 1.4, 1.2])
        variants = {f"{p['chronos']}__conformal": "Chronos-2 + conformal", f"{p['chronos']}__native": "Chronos-2 native",
                    f"{p['lightgbm']}__conformal": "LightGBM + conformal", f"{p['lightgbm']}_qr__native": "LightGBM quantile regression"}
        variant = c3.selectbox("Forecast variant", list(variants), format_func=variants.get, key="pk_variant")
        policy = c4.selectbox("Threshold policy", HOURLY_POLICIES, index=HOURLY_POLICIES.index("rolling28_p95"), key="pk_policy_alert",
                              format_func=lambda x: f"{x} (primary)" if POLICIES[x].primary_for else x)
        days = issue_days(data, "test" if period == "test" else "val")
        issue = c5.select_slider("Issue date", options=list(days), value=days[len(days) // 2], format_func=lambda t: f"{t:%d %b}", key=f"pk_issue_{period}")
        a = alert_frame(data, zone, issue, variant, policy)
        if a.empty or a["threshold"].isna().all():
            ui.note("No interval or no threshold is available for this selection.", "warn")
        else:
            st.plotly_chart(alert_bars_fig(a, float(a["threshold"].iloc[0]), zone), use_container_width=True)
        cal = data.table("peak_alert_calibration")
        cal = cal[(cal["period"] == period) & (cal["zone"] == zone) & (cal["policy"] == policy) & (cal["variant"] == variant)].copy()
        cal = cal[["alert_level", "n_hours", "high_load_hours", "event_rate_%", "wilson_low_%", "wilson_high_%", "expected_if_calibrated"]]
        st.markdown(f"**Do the alert levels mean what they say?** Observed share of hours that really reached the threshold, over the whole {PERIOD_LABELS[period].lower()} block:")
        ui.show_table(cal, digits=1)
        st.caption("If the 80 % interval were calibrated, 'Confident alert' hours should reach the threshold at least ~90 % of the time and 'Clear' hours at most ~10 %. "
                   "'n/a' = the level never occurred in this selection. Intervals are not independent from hour to hour, so the Wilson ranges are optimistic.")
