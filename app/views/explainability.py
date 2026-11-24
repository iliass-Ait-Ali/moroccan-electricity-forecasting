from __future__ import annotations

import streamlit as st
import ui

from moroccan_energy.app_data import ZONE_LABELS, ZONES
from moroccan_energy.explain import FEATURE_FAMILIES
from moroccan_energy.viz import permutation_importance_fig, shap_share_fig

NEEDED = ["m7_lgbm_permutation_importance", "m7_lgbm_shap_by_family", "m7_lgbm_gain_by_family"]


def render(data) -> None:
    ui.header("Explainability", "What the LightGBM model relies on, measured on the validation block, and what cannot be explained here")
    missing = [n for n in NEEDED if data.table(n).empty]
    if missing:
        st.error("Missing M7 tables: " + ", ".join(missing) + ". Run `python scripts/run_explainability.py` to create them.")
        return
    perm, shap, gain = (data.table(n) for n in NEEDED)

    ui.note("<b>Scope.</b> Only <b>LightGBM <code>S0</code></b> is explained. There is <b>no comparable explanation for Chronos-2</b>: it is a pretrained model used zero-shot. "
            "The only evidence about its inputs is the covariate ablation of Phase 2 (mean validation WAPE 4.05 % without covariates, 3.88 % with calendar covariates, "
            "3.91 % with calendar + past weather). Everything below uses the <b>validation</b> block (1 Sep - 30 Oct 2017), one model per zone fitted on 1 Sep; "
            "the test block is not used.")

    st.subheader("Which feature families matter? (grouped permutation importance)")
    st.plotly_chart(permutation_importance_fig(perm), use_container_width=True)
    base = perm.groupby("zone")["baseline_wape_pct"].first()
    st.caption("Each family's columns are shuffled together across the 2,880 validation rows of a zone (10 shuffles, whiskers = 1 standard deviation) and the increase in WAPE is measured. "
               "Unshuffled WAPE of these single-fit models: " + ", ".join(f"{ZONE_LABELS[z]} {base[z]:.2f} %" for z in ZONES) +
               " (the weekly-refit backtest scores 3.33 / 4.50 / 4.66 %).")
    ui.note("<b>How to read it.</b> The model is driven almost entirely by the <b>same-hour lags</b> (the load at this clock hour 1-7 days earlier): shuffling them adds "
            "14-16 points of WAPE. Hour/day-of-week and sunset matter next; holidays matter a little in Zones 1-2 (Eid al-Adha on 1-2 Sep and 1 Muharram on 22 Sep fall in validation). "
            "<b>Ramadan is exactly 0</b> because no validation day is in Ramadan, not because Ramadan is irrelevant. "
            "Families overlap in information (recent level and same-hour lags both carry the current load level), so a small value means <i>replaceable</i>, not <i>useless</i>.")

    st.subheader("How the attribution changes with the forecast step (TreeSHAP)")
    zone = st.selectbox("Zone", ZONES, format_func=ZONE_LABELS.get, key="xp_zone")
    st.plotly_chart(shap_share_fig(shap, zone), use_container_width=True)
    st.caption("TreeSHAP contributions computed by LightGBM itself (pred_contrib), in units of the relative target (load / mean of the last 168 h), summed within each family and "
               "averaged as absolute values. The 168-h mean multiplies the prediction outside the trees, so it is not attributed to any family. A family that is constant in validation "
               "(Ramadan) still receives a small constant attribution because SHAP measures deviations from the training average, which includes Ramadan days.")

    st.subheader("Tables")
    t1, t2, t3 = st.tabs(["Permutation importance", "TreeSHAP shares", "Split-gain shares"])
    with t1:
        ui.show_table(perm.assign(zone=perm["zone"].map(ZONE_LABELS))[["zone", "family", "n_features", "wape_increase_pp", "wape_increase_sd_pp"]],
                      digits={"n_features": 0, "wape_increase_pp": 3, "wape_increase_sd_pp": 3}, max_height=420)
    with t2:
        piv = shap[shap["steps"] == "all steps"].pivot_table(index="family", columns="zone", values="share_pct").rename(columns=ZONE_LABELS).reset_index()
        ui.show_table(piv, digits={c: 1 for c in piv.columns if c != "family"}, max_height=420)
    with t3:
        piv = gain.pivot_table(index="family", columns="zone", values="gain_share_pct").rename(columns=ZONE_LABELS).reset_index()
        ui.show_table(piv, digits={c: 1 for c in piv.columns if c != "family"}, max_height=420)
        st.caption("Split gain is LightGBM's built-in importance. It is biased towards features with many split points and says nothing about the effect on accuracy; it is shown for comparison only.")

    with st.expander("Feature families (which columns belong to which family)"):
        st.markdown("\n".join(f"* **{fam}:** " + ", ".join(f"`{c}`" for c in cols) for fam, cols in FEATURE_FAMILIES.items()))
    st.caption("Importance describes what this fitted model uses, not what causes electricity demand. Source: reports/m7/, produced by scripts/run_explainability.py.")
