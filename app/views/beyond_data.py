from __future__ import annotations

import pandas as pd
import streamlit as st
import ui

from moroccan_energy.app_data import ZONE_LABELS, ZONES
from moroccan_energy.viz import beyond_data_fig

# names in reports/m8 (forecast() model names) -> names used by the replay pages
MODEL_KEYS = {"chronos2_C1": "chronos", "lgbm_S0": "lightgbm", "snaive_mean7": "baseline"}


def render(data) -> None:
    ui.header("Beyond the Data", "One precomputed 48-hour forecast past the last observation - shown for illustration, never scored", kind="beyond")
    fc = data.beyond
    if fc.empty:
        st.error("The beyond-the-data forecast has not been generated. Run `python scripts/make_beyond_data_forecast.py` (heavy environment for Chronos-2).")
        return
    labels, colors = data.model_labels(), ui.color_map(data)
    p = data.primary
    lab = {m: labels[p[k]] for m, k in MODEL_KEYS.items()}
    col = {m: colors[p[k]] for m, k in MODEL_KEYS.items()}

    ui.note("<b>Why this page is separate.</b> Every other page replays backtest forecasts that can be compared with what happened. Here the dataset has ended "
            "(last observation 30 Dec 2017 23:00; 31 Dec 2017 is absent from the UCI file), so <b>there is nothing to compare with</b>: no error, no accuracy, no interval coverage "
            "can be computed. The forecast was made once by <code>scripts/make_beyond_data_forecast.py</code> with the validated <code>forecast()</code> function and the frozen models; "
            "the app only displays it.", "warn")

    zone = st.selectbox("Zone", ZONES, format_func=ZONE_LABELS.get, key="bd_zone")
    z = fc[fc["zone"] == zone]
    issue = z["issue_time"].iloc[0]
    hist = data.hourly[zone].loc[issue - pd.Timedelta(days=7): issue - pd.Timedelta(hours=1)]
    st.plotly_chart(beyond_data_fig(hist, z, lab, col, zone), use_container_width=True)
    st.caption("31 Dec 2017 is a Sunday; 1 Jan 2018 is a Monday and a public holiday (New Year's Day), which the calendar features know about (M5 added January 2018 to the "
               "verified calendar). The band is Chronos-2's native 80 / 95 % quantile interval; on the test block those intervals covered 82.4 % / 97.8 %, "
               "but that calibration is not evidence about these two particular days.")

    st.subheader("Forecast summary (no observed values)")
    rows = []
    for m in MODEL_KEYS:
        g = z[z["model"] == m]
        if g.empty:
            continue
        for day, d in g.groupby(g["target_time"].dt.normalize()):
            k = d["y_pred"].idxmax()
            rows.append({"model": lab[m], "day": f"{day:%a %d %b %Y}", "mean forecast": d["y_pred"].mean(), "peak forecast": d["y_pred"].max(),
                         "peak hour": int(d.loc[k, "target_time"].hour), "observed": float("nan")})
    ui.show_table(pd.DataFrame(rows), digits={"mean forecast": 0, "peak forecast": 0, "peak hour": 0, "observed": 0}, max_height=360)
    st.caption("Assumed kW. 'observed' is n/a because no data exist for these hours - it is not zero.")
    st.download_button("Download this forecast (CSV)", z.to_csv(index=False).encode("utf-8"), file_name=f"beyond_data_forecast_{zone}.csv", mime="text/csv", key="bd_dl")
