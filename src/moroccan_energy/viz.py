"""Plotly figure builders for the dashboard (pure functions: DataFrames in, ``go.Figure`` out; no Streamlit)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .app_data import PERIOD_RANGES, ZONE_LABELS, ZONES

ZONE_COLOR = {"zone_1": "#2a78d6", "zone_2": "#eb6834", "zone_3": "#1baf7a"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BASE_COLOR, LGBM_COLOR, CHRONOS_COLOR, ACTUAL_COLOR, ALERT_COLOR = "#6b7280", "#2a78d6", "#eb6834", INK, "#d03b3b"
ALERT_COLORS = {"Confident alert": "#d03b3b", "Watch": "#fab219", "Clear": "#9ca3af"}
BLOCK_FILL = {"warmup": "rgba(228,227,223,0.55)", "val": "rgba(158,197,244,0.30)", "test": "rgba(238,157,150,0.30)"}


def _layout(fig: go.Figure, title: str, y_title: str = "", height: int = 420, legend_below: bool = True) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0.0, "xanchor": "left", "font": {"size": 16, "color": INK}}, height=height,
        margin={"l": 60, "r": 20, "t": 60, "b": 95}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Segoe UI, system-ui, sans-serif", "color": INK_2, "size": 12}, hovermode="x unified",
        legend={"orientation": "h", "y": -0.30 if legend_below else 1.12, "x": 0, "font": {"size": 11}},
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID, title_text=y_title)
    return fig


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _add_blocks(fig: go.Figure, row: int | None = None) -> None:
    for per, (a, b) in PERIOD_RANGES.items():
        kw = {} if row is None else {"row": row, "col": 1}
        fig.add_vrect(x0=pd.Timestamp(a), x1=pd.Timestamp(b) + pd.Timedelta("2D"), fillcolor=BLOCK_FILL[per], line_width=0, layer="below", **kw)


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
def levels_over_time_fig(hourly: pd.DataFrame) -> go.Figure:
    daily = hourly[ZONES].resample("D").mean()
    fig = go.Figure()
    _add_blocks(fig)
    for z in ZONES:
        fig.add_trace(go.Scatter(x=daily.index, y=daily[z], mode="lines", line={"width": 0.8, "color": _rgba(ZONE_COLOR[z], 0.35)}, name=f"{ZONE_LABELS[z]} daily mean",
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=daily.index, y=daily[z].rolling(7, center=True).mean(), mode="lines", line={"width": 2.5, "color": ZONE_COLOR[z]},
                                 name=f"{ZONE_LABELS[z]} (7-day mean)", hovertemplate="%{y:,.0f}"))
    for text, x in (("warm-up", "2017-07-15"), ("validation", "2017-10-01"), ("test", "2017-12-01")):
        fig.add_annotation(x=x, y=1.0, yref="paper", text=text, showarrow=False, font={"size": 11, "color": INK_2}, yanchor="bottom")
    return _layout(fig, "Average demand per zone (assumed kW), 2017 - shaded blocks are the backtest periods", "average hourly demand (assumed kW)", 430)


def daily_profile_fig(hourly: pd.DataFrame, zone: str) -> go.Figure:
    d = hourly.assign(hour=hourly.index.hour, kind=np.where(hourly["is_public_holiday"], "public holiday", np.where(hourly["is_weekend"], "weekend", "weekday")))
    fig = go.Figure()
    styles = {"weekday": ("solid", INK), "weekend": ("dash", "#6b7280"), "public holiday": ("dot", ALERT_COLOR)}
    for kind, (dash, col) in styles.items():
        p = d[d["kind"] == kind].groupby("hour")[zone].mean()
        fig.add_trace(go.Scatter(x=p.index, y=p.values, mode="lines", name=kind, line={"dash": dash, "color": col, "width": 2.4}, hovertemplate="%{y:,.0f}"))
    fig.update_xaxes(title_text="hour of day (dataset clock)", dtick=3)
    return _layout(fig, f"{ZONE_LABELS[zone]} - average daily profile by day type", "average demand (assumed kW)", 380)


def heatmap_fig(hourly: pd.DataFrame, zone: str) -> go.Figure:
    m = hourly.pivot_table(index=hourly.index.hour, columns=hourly.index.normalize(), values=zone)
    fig = go.Figure(go.Heatmap(z=m.values, x=m.columns, y=m.index, colorscale=[[0, "#cde2fb"], [0.5, "#3987e5"], [1, "#0d366b"]],
                               colorbar={"title": "kW (assumed)"}, hovertemplate="%{x|%d %b} %{y}:00<br>%{z:,.0f}<extra></extra>"))
    fig.update_yaxes(title_text="hour of day", dtick=6)
    return _layout(fig, f"{ZONE_LABELS[zone]} - demand by day and hour", "", 360)


# --------------------------------------------------------------------------- #
# Forecast explorer
# --------------------------------------------------------------------------- #
def forecast_fig(history: pd.Series, fs: pd.DataFrame, model_labels: dict[str, str], model_colors: dict[str, str], interval: pd.DataFrame | None = None,
                 interval_label: str = "", threshold: float | None = None, issue_time: pd.Timestamp | None = None, zone: str = "") -> go.Figure:
    fig = go.Figure()
    if interval is not None and len(interval):
        for lvl, alpha in ((95, 0.12), (80, 0.25)):
            fig.add_trace(go.Scatter(x=list(interval["target_time"]) + list(interval["target_time"])[::-1], y=list(interval[f"hi_{lvl}"]) + list(interval[f"lo_{lvl}"])[::-1],
                                     fill="toself", fillcolor=_rgba(CHRONOS_COLOR, alpha), line={"width": 0}, hoverinfo="skip", name=f"{lvl} % interval ({interval_label})"))
    fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines", name="observed before the issue time", line={"color": INK_2, "width": 1.6, "dash": "dot"}))
    fig.add_trace(go.Scatter(x=fs["target_time"], y=fs["actual"], mode="lines", name="observed outcome", line={"color": ACTUAL_COLOR, "width": 2.6}))
    for m, col in model_colors.items():
        if m in fs.columns:
            fig.add_trace(go.Scatter(x=fs["target_time"], y=fs[m], mode="lines", name=model_labels.get(m, m), line={"color": col, "width": 2}))
    if threshold is not None and np.isfinite(threshold):
        fig.add_hline(y=threshold, line={"color": ALERT_COLOR, "dash": "dash", "width": 1.4}, annotation_text="rolling alert threshold", annotation_position="top left",
                      annotation_font={"color": ALERT_COLOR, "size": 11})
    if issue_time is not None:
        fig.add_vline(x=issue_time, line={"color": INK, "width": 1.2})
        fig.add_annotation(x=issue_time, y=1.0, yref="paper", text="issue time", showarrow=False, yanchor="bottom", xanchor="right", font={"size": 11})
    return _layout(fig, f"{ZONE_LABELS.get(zone, zone)} - 48-hour forecast issued at 00:00 (historical replay)", "demand (assumed kW)", 470)


# --------------------------------------------------------------------------- #
# Peak analytics
# --------------------------------------------------------------------------- #
def daily_peak_fig(peaks: pd.DataFrame, thresholds: pd.DataFrame, models: dict[str, str], colors: dict[str, str], zone: str, policy_label: str) -> go.Figure:
    """Daily actual peak vs forecast peak (forecast day 1) with the rolling daily-maximum alert threshold."""
    fig = go.Figure()
    one = peaks[(peaks["zone"] == zone) & (peaks["day"] == 1)]
    actual = one.drop_duplicates("issue_time").sort_values("issue_time")
    fig.add_trace(go.Scatter(x=actual["issue_time"], y=actual["peak_true"], mode="lines+markers", name="actual daily peak", line={"color": ACTUAL_COLOR, "width": 2.4}, marker={"size": 5}))
    for m, label in models.items():
        s = one[one["model"] == m].sort_values("issue_time")
        fig.add_trace(go.Scatter(x=s["issue_time"], y=s["peak_pred"], mode="lines", name=label, line={"color": colors[m], "width": 1.8}))
    th = thresholds[thresholds["zone"] == zone].sort_values("issue_time")
    fig.add_trace(go.Scatter(x=th["issue_time"], y=th["threshold"], mode="lines", name=policy_label, line={"color": ALERT_COLOR, "dash": "dash", "width": 1.6}))
    return _layout(fig, f"{ZONE_LABELS[zone]} - daily peak: actual vs forecast (day 1) and rolling alert threshold", "daily peak (assumed kW)", 440)


def peak_hour_fig(peaks: pd.DataFrame, models: dict[str, str], colors: dict[str, str], zone: str) -> go.Figure:
    fig = go.Figure()
    for m, label in models.items():
        s = peaks[(peaks["zone"] == zone) & (peaks["model"] == m)]
        counts = s["hour_err"].clip(-4, 4).value_counts(normalize=True).reindex(range(-4, 5), fill_value=0) * 100
        fig.add_trace(go.Bar(x=counts.index, y=counts.values, name=label, marker_color=colors[m]))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="peak-hour error (forecast - actual, hours; clipped at +-4)", dtick=1)
    return _layout(fig, f"{ZONE_LABELS[zone]} - timing of the daily peak", "% of forecast days", 360)


def alert_bars_fig(df: pd.DataFrame, threshold: float, zone: str) -> go.Figure:
    """Hourly forecast bars coloured by uncertainty-based alert level; ``df`` has target_time, y_pred, lo_80, hi_80, y_true, level."""
    fig = go.Figure()
    for lvl, col in ALERT_COLORS.items():
        s = df[df["level"] == lvl]
        if len(s):
            fig.add_trace(go.Bar(x=s["target_time"], y=s["y_pred"], marker_color=col, name=lvl, error_y={"type": "data", "symmetric": False, "array": s["hi_80"] - s["y_pred"],
                                                                                                          "arrayminus": s["y_pred"] - s["lo_80"], "color": INK_2, "thickness": 1}))
    fig.add_trace(go.Scatter(x=df["target_time"], y=df["y_true"], mode="markers", marker={"color": ACTUAL_COLOR, "size": 6, "symbol": "diamond"}, name="observed outcome"))
    fig.add_hline(y=threshold, line={"color": ALERT_COLOR, "dash": "dash"}, annotation_text="rolling threshold", annotation_position="top left")
    lo = float(np.nanmin(df["lo_80"])) if df["lo_80"].notna().any() else None
    if lo is not None:
        fig.update_yaxes(range=[0.55 * lo, None])
    fig.update_layout(barmode="overlay")
    return _layout(fig, f"{ZONE_LABELS[zone]} - alert levels from the 80 % interval", "demand (assumed kW)", 420)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def horizon_fig(step_table: pd.DataFrame, models: dict[str, str], colors: dict[str, str], zone: str, period: str) -> go.Figure:
    fig = go.Figure()
    for m, label in models.items():
        s = step_table[(step_table["zone"] == zone) & (step_table["model"] == m) & (step_table["period"] == period)].sort_values("h")
        fig.add_trace(go.Scatter(x=s["h"], y=s["WAPE_%"], mode="lines", name=label, line={"color": colors[m], "width": 2.2}))
    fig.add_vline(x=24.5, line={"color": GRID, "width": 2})
    fig.update_xaxes(title_text="forecast step (1 = 00:00 of the issue day)", dtick=6)
    return _layout(fig, f"{ZONE_LABELS[zone]} - WAPE by forecast step", "WAPE (%)", 380)


def coverage_fig(cov: pd.DataFrame) -> go.Figure:
    """Empirical vs nominal coverage with block-bootstrap intervals; ``cov`` has variant, nominal_%, coverage_%, ci_low_%, ci_high_%."""
    fig = go.Figure()
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#6b7280"]
    for i, (v, g) in enumerate(cov.groupby("variant")):
        g = g.sort_values("nominal_%")
        fig.add_trace(go.Scatter(x=g["nominal_%"] + (i - 2) * 0.35, y=g["coverage_%"], mode="markers", name=v, marker={"size": 9, "color": palette[i % 5]},
                                 error_y={"type": "data", "symmetric": False, "array": g["ci_high_%"] - g["coverage_%"], "arrayminus": g["coverage_%"] - g["ci_low_%"], "thickness": 1.4}))
    fig.add_trace(go.Scatter(x=[78, 97], y=[78, 97], mode="lines", line={"color": GRID, "dash": "dash"}, name="perfect calibration", hoverinfo="skip"))
    fig.update_xaxes(title_text="nominal level (%)", tickvals=[80, 95])
    return _layout(fig, "Interval calibration: empirical coverage with 7-day-block bootstrap intervals", "empirical coverage (%)", 400)


def daily_error_fig(by_date: pd.DataFrame, models: dict[str, str], colors: dict[str, str], zone: str, spans: dict[str, tuple[str, str]] | None = None) -> go.Figure:
    fig = go.Figure()
    for name, (a, b) in (spans or {}).items():
        fig.add_vrect(x0=pd.Timestamp(a), x1=pd.Timestamp(b) + pd.Timedelta("1D"), fillcolor="rgba(250,178,25,0.16)", line_width=0, layer="below",
                      annotation_text=name, annotation_position="top left", annotation_font={"size": 10, "color": INK_2})
    for m, label in models.items():
        s = by_date[(by_date["zone"] == zone) & (by_date["model"] == m)].sort_values("target_date")
        fig.add_trace(go.Scatter(x=pd.to_datetime(s["target_date"]), y=s["WAPE_%"], mode="lines", name=label, line={"color": colors[m], "width": 1.9}))
    return _layout(fig, f"{ZONE_LABELS[zone]} - daily WAPE of the stored forecasts (each target day is forecast twice)", "WAPE (%)", 400)


def event_study_fig(es: pd.DataFrame, models: dict[str, str], colors: dict[str, str], zone: str, highlight: tuple[str, str] = ("2017-11-19", "2017-11-21")) -> go.Figure:
    """Daily mean actual vs day-1 forecast vs the levels seen at the issue time (event study around a level change)."""
    d = es[es["zone"] == zone].copy()
    d["date"] = pd.to_datetime(d["date"])
    fig = go.Figure()
    fig.add_vrect(x0=pd.Timestamp(highlight[0]), x1=pd.Timestamp(highlight[1]) + pd.Timedelta("1D"), fillcolor="rgba(208,59,59,0.12)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=d["date"], y=d["actual_daily_mean"], mode="lines+markers", name="actual daily mean", line={"color": ACTUAL_COLOR, "width": 2.6}))
    fig.add_trace(go.Scatter(x=d["date"], y=d["mean_168_seen"], mode="lines", name="mean of the last 168 h at the issue time", line={"color": INK_2, "dash": "dot", "width": 1.6}))
    fig.add_trace(go.Scatter(x=d["date"], y=d["mean_24_seen"], mode="lines", name="mean of the last 24 h at the issue time", line={"color": INK_2, "dash": "dash", "width": 1.6}))
    for m, label in models.items():
        col = f"forecast_mean__{m}"
        if col in d:
            fig.add_trace(go.Scatter(x=d["date"], y=d[col], mode="lines", name=f"{label} - day-1 forecast mean", line={"color": colors[m], "width": 2}))
    return _layout(fig, f"{ZONE_LABELS[zone]} - what the forecasts saw and predicted around the level change (red band: 19-21 Nov)", "daily mean demand (assumed kW)", 440)


def level_shape_fig(summary: pd.DataFrame, models: dict[str, str], colors: dict[str, str], period: str = "test") -> go.Figure:
    s = summary[summary["period"] == period]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("mean absolute daily level error (%)", "share of squared error due to level (%)"), horizontal_spacing=0.12)
    for m, label in models.items():
        g = s[s["model"] == m].set_index("zone").reindex(ZONES)
        fig.add_trace(go.Bar(x=[ZONE_LABELS[z] for z in ZONES], y=g["mean_abs_level_err_pct"], name=label, marker_color=colors[m], legendgroup=m), row=1, col=1)
        fig.add_trace(go.Bar(x=[ZONE_LABELS[z] for z in ZONES], y=g["level_share_of_squared_error_%"], name=label, marker_color=colors[m], legendgroup=m, showlegend=False), row=1, col=2)
    fig.update_layout(barmode="group")
    return _layout(fig, "Is the error about the level of the day or about its shape?", "", 380)


def thresholds_fig(th: pd.DataFrame, hourly: pd.DataFrame, zone: str, policies: dict[str, str]) -> go.Figure:
    """Causal alert thresholds over time against the observed daily maximum (shows how each policy follows the level)."""
    fig = go.Figure()
    daily_max = hourly[zone].resample("D").max()
    daily_max = daily_max.loc["2017-06-01":]
    fig.add_trace(go.Scatter(x=daily_max.index, y=daily_max.values, mode="lines", name="observed daily maximum", line={"color": "rgba(11,11,11,0.45)", "width": 1.3}))
    palette = {"expanding_p95": "#6b7280", "rolling28_p95": "#d03b3b", "rolling7_p95": "#fab219", "rolling28_dailymax_p80": "#6250d6"}
    dash = {"expanding_p95": "dot", "rolling28_p95": "solid", "rolling7_p95": "dash", "rolling28_dailymax_p80": "dashdot"}
    for pol, label in policies.items():
        s = th[(th["zone"] == zone) & (th["policy"] == pol)].sort_values("issue_time")
        fig.add_trace(go.Scatter(x=pd.to_datetime(s["issue_time"]), y=s["threshold"], mode="lines", name=label, line={"color": palette.get(pol, "#2a78d6"), "dash": dash.get(pol, "solid"), "width": 2.4}))
    _add_blocks(fig)
    return _layout(fig, f"{ZONE_LABELS[zone]} - alert thresholds available at each issue time (strictly causal)", "assumed kW", 430)


# --------------------------------------------------------------------------- #
# Explainability (M7)
# --------------------------------------------------------------------------- #
STEP_COLORS = {"steps 1-6": "#9ec5f4", "steps 7-24": "#5598e7", "steps 25-48": "#1c5cab"}  # one hue, light -> dark = near -> far


def permutation_importance_fig(perm: pd.DataFrame) -> go.Figure:
    """Grouped horizontal bars: WAPE increase (pp) when a feature family is permuted, one bar per zone, +-1 sd whiskers."""
    order = perm.groupby("family")["wape_increase_pp"].mean().sort_values().index.tolist()
    fig = go.Figure()
    for z in reversed(ZONES):  # horizontal groups draw the first trace at the bottom; reverse so Zone 1 is on top
        g = perm[perm["zone"] == z].set_index("family").reindex(order)
        fig.add_trace(go.Bar(y=order, x=g["wape_increase_pp"], orientation="h", name=ZONE_LABELS[z], marker_color=ZONE_COLOR[z],
                             error_x={"type": "data", "array": g["wape_increase_sd_pp"], "thickness": 1, "width": 3, "color": INK_2},
                             hovertemplate="%{y}<br>" + ZONE_LABELS[z] + ": +%{x:.3f} pp<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, hovermode="closest", legend_traceorder="reversed")
    fig = _layout(fig, "WAPE increase when a feature family is shuffled (validation block, percentage points)", "", 460)
    fig.update_xaxes(title_text="increase in WAPE (pp); 0 = the model does not rely on it")
    return fig


def shap_share_fig(shap: pd.DataFrame, zone: str) -> go.Figure:
    """Share of mean |TreeSHAP| per family for one zone, split by forecast-step bucket."""
    d = shap[(shap["zone"] == zone) & (shap["steps"] != "all steps")]
    order = d.groupby("family")["share_pct"].mean().sort_values().index.tolist()
    fig = go.Figure()
    for step, col in reversed(list(STEP_COLORS.items())):
        g = d[d["steps"] == step].set_index("family").reindex(order)
        fig.add_trace(go.Bar(y=order, x=g["share_pct"], orientation="h", name=step, marker_color=col,
                             hovertemplate="%{y}<br>" + step + ": %{x:.1f} %<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, hovermode="closest", legend_traceorder="reversed")
    fig = _layout(fig, f"{ZONE_LABELS[zone]}: share of the mean |TreeSHAP| contribution by family and forecast step", "", 460)
    fig.update_xaxes(title_text="share of total attribution (%)")
    return fig


# --------------------------------------------------------------------------- #
# Beyond the data (M8): no observed outcome exists
# --------------------------------------------------------------------------- #
def beyond_data_fig(history: pd.Series, fc: pd.DataFrame, model_labels: dict[str, str], model_colors: dict[str, str], zone: str) -> go.Figure:
    """Last observed week + the NOT-evaluated forecast; Chronos-2 80 / 95 % native band if its quantiles are present."""
    fig = go.Figure()
    issue = fc["issue_time"].iloc[0]
    end = fc["target_time"].max() + pd.Timedelta(hours=1)
    fig.add_vrect(x0=issue, x1=end, fillcolor="rgba(124,58,237,0.06)", line_width=0, layer="below")
    ch = fc[fc["q_0.1"].notna()] if "q_0.1" in fc else fc.iloc[0:0]
    if len(ch):
        for lo, hi, lvl, alpha in (("q_0.025", "q_0.975", 95, 0.12), ("q_0.1", "q_0.9", 80, 0.25)):
            fig.add_trace(go.Scatter(x=list(ch["target_time"]) + list(ch["target_time"])[::-1], y=list(ch[hi]) + list(ch[lo])[::-1], fill="toself",
                                     fillcolor=_rgba(CHRONOS_COLOR, alpha), line={"width": 0}, hoverinfo="skip", name=f"Chronos-2 {lvl} % native interval"))
    fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines", name="last observed week", line={"color": ACTUAL_COLOR, "width": 1.8},
                             hovertemplate="%{y:,.0f}"))
    for m, col in model_colors.items():
        g = fc[fc["model"] == m]
        if len(g):
            fig.add_trace(go.Scatter(x=g["target_time"], y=g["y_pred"], mode="lines", name=model_labels.get(m, m), line={"color": col, "width": 2},
                                     hovertemplate="%{y:,.0f}"))
    fig.add_vline(x=issue, line={"color": INK, "width": 1.2})
    fig.add_annotation(x=issue, y=1.0, yref="paper", text="end of data / issue time", showarrow=False, yanchor="bottom", xanchor="right", font={"size": 11})
    fig.add_annotation(x=issue + (end - issue) / 2, y=1.0, yref="paper", text="no observations exist", showarrow=False, yanchor="bottom",
                       font={"size": 11, "color": "#7c3aed"})
    return _layout(fig, f"{ZONE_LABELS.get(zone, zone)} - forecast issued 31 Dec 2017 00:00 (NOT evaluated)", "demand (assumed kW)", 470)
