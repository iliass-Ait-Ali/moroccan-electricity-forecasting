"""Moroccan electricity forecasting - decision-intelligence dashboard (historical Tetouan backtest, 2017).

Run from the project root:   streamlit run app/streamlit_app.py

The app replays stored outputs of the Phase 2 backtest and the Phase 3A analyses. It needs no GPU, no model
weights and no network access, and it cannot produce a live forecast. The "Beyond the Data" page shows one
precomputed, NOT evaluated forecast issued at 2017-12-31 00:00 (M8), kept apart from the replay pages.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ui  # noqa: E402
from views import beyond_data, explainability, forecast_explorer, methodology, model_evaluation, overview, peak_analytics, zone_diagnostics  # noqa: E402

PAGES = {
    "Overview": overview,
    "Forecast Explorer": forecast_explorer,
    "Peak Analytics": peak_analytics,
    "Model Evaluation": model_evaluation,
    "Zone Diagnostics": zone_diagnostics,
    "Explainability": explainability,
    "Beyond the Data": beyond_data,
    "Methodology & Limitations": methodology,
}


def main() -> None:
    st.set_page_config(page_title="Moroccan load forecasting - Tetouan 2017 backtest", page_icon=None, layout="wide", initial_sidebar_state="expanded")
    ui.chrome()
    st.sidebar.markdown("### Moroccan Electricity Forecasting")
    st.sidebar.caption("Decision intelligence on a historical backtest (Tetouan, 2017)")
    page = st.sidebar.radio("Navigate", list(PAGES), key="page", label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.caption("Replay of stored 2017 results, plus one clearly separated forecast past the end of the data (not evaluated). "
                       "No live data, no 2026 forecasts. Units unverified (assumed kW). Zone-level demand of three Tetouan networks, not national demand.")
    data = ui.get_data()
    PAGES[page].render(data)


main()
