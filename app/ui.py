"""Shared Streamlit helpers: cached data loading, page chrome, small formatting utilities.

This file contains presentation code only. All data preparation, metrics and decision logic live in
``src/moroccan_energy`` (``app_data``, ``viz``, ``peak_decision``, ``audit``, ``diagnostics``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from moroccan_energy.app_data import BEYOND_DATA_NOTE, DATA_COVERAGE, NOT_LIVE_NOTE, UNIT_NOTE, AppData, load_app_data  # noqa: E402

CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.01em;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
[data-testid="stMetricLabel"] p {color: #52514e; font-size: 0.82rem;}
.banner {border-left: 5px solid #d03b3b; background: #fff4f3; padding: 0.7rem 1rem; border-radius: 4px; font-size: 0.92rem; margin-bottom: 1rem;}
.note {border-left: 5px solid #2a78d6; background: #f1f6fd; padding: 0.7rem 1rem; border-radius: 4px; font-size: 0.92rem; margin: 0.5rem 0 1rem 0;}
.warn {border-left: 5px solid #fab219; background: #fffaf0; padding: 0.7rem 1rem; border-radius: 4px; font-size: 0.92rem; margin: 0.5rem 0 1rem 0;}
.beyond {border-left: 5px solid #7c3aed; background: #f5f0ff; padding: 0.7rem 1rem; border-radius: 4px; font-size: 0.92rem; margin-bottom: 1rem;}
.small {color: #52514e; font-size: 0.85rem;}
</style>
"""


@st.cache_resource(show_spinner="Loading stored backtest outputs...")
def get_data() -> AppData:
    return load_app_data(ROOT)


def chrome() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def banner() -> None:
    """Shown on every page: these are replays of a 2017 backtest, not live forecasts."""
    st.markdown(f'<div class="banner"><b>Historical backtest - not a live forecast.</b> {NOT_LIVE_NOTE} '
                f'Coverage: {DATA_COVERAGE}. Power units are unverified: <b>{UNIT_NOTE}</b>.</div>', unsafe_allow_html=True)


def note(text: str, kind: str = "note") -> None:
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def beyond_banner() -> None:
    """Shown only on the M8 page: a forecast with no observed outcome, deliberately styled differently from the replay banner."""
    st.markdown(f'<div class="beyond"><b>Not evaluated - forecast beyond the end of the data. Not a live forecast.</b> {BEYOND_DATA_NOTE} '
                f'Power units are unverified: <b>{UNIT_NOTE}</b>.</div>', unsafe_allow_html=True)


def header(title: str, subtitle: str, kind: str = "replay") -> None:
    st.title(title)
    st.caption(subtitle)
    beyond_banner() if kind == "beyond" else banner()


def show_table(df: pd.DataFrame, na: str = "n/a", digits: int | dict[str, int] = 2, hide_index: bool = True, max_height: int = 760) -> None:
    """Display a table where missing values are shown as 'n/a' (unavailable), never as 0.

    Integer-valued float columns are shown without decimals, headers are prettified and the table is tall enough to show
    all rows (up to ``max_height`` pixels).
    """
    out = df.copy()
    for c in list(out.columns):
        col = out[c]
        d = digits.get(c, 2) if isinstance(digits, dict) else digits
        if pd.api.types.is_bool_dtype(col):
            out[c] = col.map({True: "yes", False: "no"})
        elif pd.api.types.is_float_dtype(col):
            vals = col.dropna()
            as_int = len(vals) > 0 and bool(np.allclose(vals, np.round(vals))) and vals.abs().max() < 1e9 and d != 0 and not isinstance(digits, dict)
            dd = 0 if as_int else d
            out[c] = col.map(lambda v, dd=dd: na if pd.isna(v) else f"{v:,.{dd}f}")
    out.columns = [str(c).replace("_", " ") for c in out.columns]
    height = int(min(max_height, 35 * (len(out) + 1) + 3))
    st.dataframe(out, use_container_width=True, hide_index=hide_index, height=height)


def require_tables(data: AppData, names: list[str]) -> bool:
    missing = [n for n in names if data.table(n).empty]
    if missing:
        st.error("Missing Phase 3A tables: " + ", ".join(missing) + ". Run `python scripts/run_phase3a.py` to create them.")
        return False
    return True


def color_map(data: AppData) -> dict[str, str]:
    p = data.primary
    return {p["chronos"]: "#eb6834", p["lightgbm"]: "#2a78d6", p["baseline"]: "#6b7280", "snaive_24": "#9ca3af", "snaive_168": "#c4c2bb"}
