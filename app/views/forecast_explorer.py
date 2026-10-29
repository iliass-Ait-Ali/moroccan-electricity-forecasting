from __future__ import annotations

import pandas as pd
import streamlit as st
import ui

from moroccan_energy.app_data import (
    PERIOD_LABELS, ZONE_LABELS, ZONES, alert_frame, forecast_slice, history_before, interval_slice, issue_days, metrics_for_forecast, threshold_for)
from moroccan_energy.peak_decision import HOURLY_POLICIES, POLICIES
from moroccan_energy.viz import forecast_fig

VARIANT_LABELS = {
    "chronos__conformal": "Chronos-2 with rolling conformal intervals", "chronos__native": "Chronos-2 native quantiles",
    "lightgbm__conformal": "LightGBM with rolling conformal intervals", "lightgbm_qr__native": "LightGBM quantile regression",
    "baseline__conformal": "Seasonal naive with rolling conformal intervals", "none": "No interval",
}


def _variant_key(data, key: str) -> str:
    p = data.primary
    return {"chronos__conformal": f"{p['chronos']}__conformal", "chronos__native": f"{p['chronos']}__native",
            "lightgbm__conformal": f"{p['lightgbm']}__conformal", "lightgbm_qr__native": f"{p['lightgbm']}_qr__native",
            "baseline__conformal": f"{p['baseline']}__conformal"}.get(key, "")


def render(data) -> None:
    ui.header("Forecast Explorer", "Replay one historical 48-hour forecast issued at 00:00 and compare it with what actually happened")
    labels, colors = data.model_labels(), ui.color_map(data)
    p = data.primary

    c1, c2, c3 = st.columns([1.1, 1, 1.4])
    period = c1.radio("Backtest block", ["warmup", "val", "test"], index=2, format_func=PERIOD_LABELS.get, key="fx_period")
    zone = c2.selectbox("Zone", ZONES, format_func=ZONE_LABELS.get, key="fx_zone")
    days = issue_days(data, period)
    issue = c3.select_slider("Forecast issue date (00:00)", options=list(days), value=days[len(days) // 2], format_func=lambda t: f"{t:%a %d %b %Y}", key=f"fx_issue_{period}")
    if period == "test":
        ui.note("This issue day belongs to the <b>frozen test block</b>: it was forecast once, after model selection was fixed on validation data.", "warn")

    c4, c5, c6 = st.columns([1.5, 1.4, 1.2])
    model_keys = [p["chronos"], p["lightgbm"], p["baseline"]]
    chosen = c4.multiselect("Models", model_keys + ["snaive_24", "snaive_168"], default=model_keys, format_func=labels.get, key="fx_models")
    interval_key = c5.selectbox("Uncertainty band", list(VARIANT_LABELS), format_func=VARIANT_LABELS.get, key="fx_interval")
    policy = c6.selectbox("Alert threshold", ["none"] + HOURLY_POLICIES, format_func=lambda x: "hidden" if x == "none" else x, key="fx_policy",
                          help="Rolling thresholds use only hourly data from before the issue time.")

    fs = forecast_slice(data, zone, issue, chosen)
    if fs.empty or not chosen:
        st.info("Select at least one model.")
        return
    interval = interval_slice(data, zone, issue, _variant_key(data, interval_key)) if interval_key != "none" else None
    thr = threshold_for(data, zone, issue, policy) if policy != "none" else None
    st.plotly_chart(forecast_fig(history_before(data, zone, issue, 72), fs, labels, {m: colors[m] for m in chosen}, interval, VARIANT_LABELS[interval_key], thr, issue, zone),
                    use_container_width=True)
    st.caption("Dotted grey: the hours already observed when the forecast was issued. Black: the outcome (known now only because this is a historical replay). "
               "Times are on the dataset's own clock; values are in assumed kW.")

    st.subheader("How did each model do on this issue day?")
    m = metrics_for_forecast(fs, chosen)
    m["model"] = m["model"].map(labels)
    ui.show_table(m, digits=2)
    if policy != "none" and thr is not None and pd.notna(thr):
        a = alert_frame(data, zone, issue, _variant_key(data, "chronos__conformal"), policy)
        if len(a):
            n_event = int(a["event"].sum())
            st.markdown(f"Rolling threshold `{policy}` at this issue time: **{thr:,.0f}** (assumed kW) - {n_event} of the 48 observed hours reached it; "
                        f"Chronos-2 + conformal flagged **{int((a['level'] == 'Confident alert').sum())}** hours as *confident alert* and "
                        f"**{int((a['level'] == 'Watch').sum())}** as *watch*.")
    elif policy != "none":
        ui.note("No rolling threshold is available for this date (not enough history before the issue time).", "warn")

    with st.expander("Forecast table (download)"):
        out = fs.rename(columns=labels)
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8"), file_name=f"forecast_{zone}_{issue:%Y%m%d}.csv", mime="text/csv", key="fx_dl")
    with st.expander("How to read this"):
        st.markdown("Each forecast is issued at **00:00** and covers the next **48 hourly steps** (step 1 = 00:00 of the issue day). It uses only information available at "
                    "that time: observed load up to 23:00 the day before, calendar/sun information and, for LightGBM/Chronos-2, nothing observed afterwards. "
                    "The uncertainty band is a *prediction interval*: an 80 % band should contain the outcome about 80 % of the time on average, not for every single hour.")
