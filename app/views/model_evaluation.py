from __future__ import annotations

import pandas as pd
import streamlit as st
import ui

from moroccan_energy.app_data import PERIOD_LABELS, ZONE_LABELS, ZONES, period_point_metrics
from moroccan_energy.viz import coverage_fig, horizon_fig

NEEDED = ["audit_wape_views", "audit_model_comparison", "audit_interval_coverage", "diag_by_step"]


def render(data) -> None:
    ui.header("Model Evaluation", "Accuracy, horizon profile, honest uncertainty about the comparison, and interval calibration")
    if not ui.require_tables(data, NEEDED):
        return
    labels, colors = data.model_labels(), ui.color_map(data)
    p = data.primary
    prim = [p["chronos"], p["lightgbm"], p["baseline"]]
    prim_labels = {m: labels[m] for m in prim}

    c1, c2 = st.columns(2)
    period = c1.radio("Backtest block", ["val", "test"], index=1, format_func=PERIOD_LABELS.get, horizontal=True, key="ev_period")
    zone = c2.selectbox("Zone", ZONES, format_func=ZONE_LABELS.get, key="ev_zone")
    if period == "test":
        ui.note("The test block was forecast <b>once</b>, after model selection was frozen on the validation block. The Chronos-2 champion title is <b>provisional</b>: "
                "one year of data, one 59-day test block, and a pretrained model whose training data are unknown.", "warn")

    st.subheader("Accuracy")
    pm = period_point_metrics(data, period, prim + ["snaive_24", "snaive_168"])
    ci = data.table("audit_wape_views")
    ci = ci[(ci["period"] == period) & (ci["view"] == "pooled 1-48")]
    rows = []
    for z in ZONES + ["mean of zones"]:
        for m in prim + ["snaive_24", "snaive_168"]:
            r = ci[(ci["unit"] == z) & (ci["model"] == m)]
            if r.empty:
                continue
            base = pm[(pm["zone"] == z) & (pm["model"] == m)]
            rows.append({"zone": ZONE_LABELS.get(z, z), "model": labels.get(m, m), "MAE": base["MAE"].iloc[0] if len(base) else float("nan"),
                         "RMSE": base["RMSE"].iloc[0] if len(base) else float("nan"), "WAPE %": r["WAPE_%"].iloc[0],
                         "95% CI (7-day blocks)": f"[{r['ci_low_%'].iloc[0]:.2f}, {r['ci_high_%'].iloc[0]:.2f}]"})
    tab = pd.DataFrame(rows)
    show = tab[tab["zone"].isin([ZONE_LABELS[zone], "mean of zones"])]
    ui.show_table(show, digits=2)
    st.caption("MAE and RMSE in assumed kW (not defined across zones of different size, hence n/a for the mean of zones); WAPE = sum|error| / sum(actual). Intervals resample 7-day blocks of issue days because consecutive 48-hour forecasts overlap "
               "(every target hour is forecast twice and those errors are correlated).")

    st.subheader("Error by forecast step")
    st.plotly_chart(horizon_fig(data.table("diag_by_step"), prim_labels, colors, zone, period), use_container_width=True)

    st.subheader("Is the Chronos-2 vs LightGBM difference real? (dependence-aware)")
    cmp = data.table("audit_model_comparison")
    pairs = {f"{labels[p['chronos']]} vs {labels[p['lightgbm']]}": (p["chronos"], p["lightgbm"]),
             f"{labels[p['chronos']]} vs {labels[p['baseline']]}": (p["chronos"], p["baseline"]),
             f"{labels[p['lightgbm']]} vs {labels[p['baseline']]}": (p["lightgbm"], p["baseline"])}
    choice = st.selectbox("Comparison (A vs B; negative = A better)", list(pairs), key="ev_pair")
    a, b = pairs[choice]
    view = st.radio("Forecast steps", ["pooled 1-48", "day 1 only (1-24)"], horizontal=True, key="ev_view",
                    help="Day 1 only: each target hour appears once (no overlap between forecasts).")
    c = cmp[(cmp["period"] == period) & (cmp["A"] == a) & (cmp["B"] == b) & (cmp["view"] == view) & (cmp["unit"].isin([zone, "mean of zones"]))].copy()
    c = c[["unit", "method", "diff_pp", "ci_low_pp", "ci_high_pp", "p_value", "excludes_zero"]].rename(
        columns={"diff_pp": "WAPE(A) - WAPE(B), pp", "ci_low_pp": "CI low", "ci_high_pp": "CI high", "p_value": "p (DM)", "excludes_zero": "excludes 0 / p<0.05"})
    ui.show_table(c, digits=3)
    from moroccan_energy.audit import robustness_summary
    rs = robustness_summary(cmp[(cmp["period"] == period) & (cmp["A"] == a) & (cmp["B"] == b) & (cmp["view"] == view) & (cmp["unit"].isin([zone, "mean of zones"]))])
    ui.show_table(rs.rename(columns={"difference_pp": "difference (pp)"}), digits=3)
    st.caption("'iid issue days' is the Phase 2 method; block and stationary bootstraps and the Diebold-Mariano test (Newey-West variance) allow for dependence between consecutive "
               "forecast origins. A conclusion that disappears when blocks get longer is fragile. DM p-values are shown only for the DM rows.")

    st.subheader("Interval calibration")
    cov = data.table("audit_interval_coverage")
    cov = cov[(cov["period"] == period) & (cov["zone"] == zone)]
    cov = cov[cov["variant"].str.contains("conformal|native")]
    st.plotly_chart(coverage_fig(cov.dropna(subset=["coverage_%"])), use_container_width=True)
    show = cov[["variant", "nominal_%", "coverage_%", "ci_low_%", "ci_high_%", "n_rows"]].rename(columns={"coverage_%": "empirical coverage %", "ci_low_%": "CI low", "ci_high_%": "CI high"})
    ui.show_table(show, digits=1)
    st.caption("Rolling conformal intervals are calibrated on forecasts whose 48-hour windows were completely observed at the issue time; they under-cover while the regime changes "
               "(validation, Zone 3) and adapt afterwards. Native Chronos-2 quantiles are conservative at 95 %.")
