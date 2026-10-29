from __future__ import annotations

import streamlit as st
import ui

from moroccan_energy.app_data import DATA_COVERAGE, UNIT_NOTE, ZONE_LABELS, ZONES, zone_descriptives
from moroccan_energy.viz import daily_profile_fig, heatmap_fig, levels_over_time_fig


def render(data) -> None:
    ui.header("Overview", "What the historical data look like - and exactly what they cover")
    h = data.hourly
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hourly observations", f"{len(h):,}", help="Built from 52,416 ten-minute readings; every hour has all 6 readings.")
    c2.metric("Zones", "3", help="Three anonymous distribution networks of Tetouan; their customers and locations are unknown.")
    c3.metric("Period", "1 Jan - 30 Dec 2017", help="One year only: 31 Dec 2017 is absent; there is no other year.")
    c4.metric("Power unit", "unverified", help=UNIT_NOTE)
    ui.note("<b>Scope.</b> " + DATA_COVERAGE + ". Zone-level demand of three local networks, <b>not</b> national Moroccan demand, and "
            "<b>not</b> current (2026) consumption. Only one year exists, so annual seasonality and one-off 2017 events cannot be separated.")

    st.plotly_chart(levels_over_time_fig(h), use_container_width=True)
    st.caption("Zones follow different slow dynamics: Zone 3 swings from summer peaks to a low winter level, Zone 2 ends the year above its January level. "
               "Shading marks the chronological backtest blocks used later (warm-up, validation, frozen test).")

    st.subheader("Daily rhythm and calendar structure")
    zone = st.selectbox("Zone", ZONES, format_func=ZONE_LABELS.get, key="overview_zone")
    left, right = st.columns([1, 1.25])
    with left:
        st.plotly_chart(daily_profile_fig(h, zone), use_container_width=True)
    with right:
        st.plotly_chart(heatmap_fig(h, zone), use_container_width=True)
    st.caption("The evening ramp (about 17:00-20:00 on the dataset clock) dominates every zone; the block of high load between 00:00 and 03:00 in "
               "late May-June is the Ramadan 2017 signature. The dataset clock is a continuous ~UTC+1 timeline (see Methodology).")

    st.subheader("Descriptive statistics (assumed kW)")
    ui.show_table(zone_descriptives(h), digits=1)
    with st.expander("What this page does not show"):
        st.markdown("- No information on customers, tariffs, outages or the meaning of the zones.\n- No data after 30 Dec 2017: nothing here describes 2018-2026.\n"
                    "- Units are not stated by the source; values are shown as *assumed kW*.\n- Wind speed in the source is a two-state artefact and is not used by any model.")
