"""Phase 3A analysis pipeline: audit, Zone 3 diagnostics and peak decision intelligence.

Reads ONLY stored Phase 2 outputs (forecasts, selection, hourly data); trains, tunes and selects nothing; writes
new tables to ``reports/phase3a/tables/``. Notebook 03 and the Streamlit app read these tables.

    python scripts/run_phase3a.py --stage audit diagnostics peaks
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moroccan_energy import audit as A  # noqa: E402
from moroccan_energy import config  # noqa: E402
from moroccan_energy import diagnostics as D  # noqa: E402
from moroccan_energy import peak_decision as P  # noqa: E402
from moroccan_energy.features import build_feature_table  # noqa: E402
from moroccan_energy.metrics import horizon_bucket, point_metrics  # noqa: E402
from moroccan_energy.preprocessing import load_processed  # noqa: E402

logger = logging.getLogger("phase3a")
ZONES = list(config.ZONES)
TABLES = config.PHASE3A_TABLES_DIR


def save(df: pd.DataFrame, name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    logger.info("saved %s (%d rows)", name, len(df))


def context():
    hourly = load_processed(ROOT / "data" / "processed" / "tetouan_hourly.csv")
    sel = json.loads((ROOT / "reports" / "phase2" / "selection.json").read_text(encoding="utf-8"))
    fc = A.load_forecasts(ROOT)
    iv = A.load_intervals(ROOT)
    primary = [sel["best_baseline"], sel["lgbm_primary"], sel["chronos_primary"]]
    return hourly, sel, fc, iv, primary


# --------------------------------------------------------------------------- #
def stage_audit(n_boot: int) -> None:
    hourly, sel, fc, iv, primary = context()
    base, lgbm, chron = primary

    save(pd.DataFrame([c.as_row() for c in A.structural_checks(fc, hourly)]), "audit_structural")

    rows = []
    for per in ("val", "test"):
        for z in ZONES:
            rows.append({"period": per, "zone": z, "model": chron, **A.overlap_structure(fc, chron, z, per)})
    save(pd.DataFrame(rows), "audit_overlap")

    issues = config.issue_days("val").append(config.issue_days("test"))
    save(A.feature_truncation_audit(hourly, ZONES, issues), "audit_feature_truncation")

    rows = []
    for mode in ("C0", "C1", "C2"):
        sample = pd.DatetimeIndex(list(issues[::10]))
        for z in ZONES:
            rows.append({"zone": z, **A.chronos_input_audit(hourly, z, sample, mode=mode, context_hours=2160)})
    ci = pd.DataFrame(rows)
    ci["future_covariates"] = ci["future_covariates"].astype(str)
    save(ci, "audit_chronos_inputs")

    (v0, v1), (t0, t1) = config.PERIODS["val"], config.PERIODS["test"]   # first, a middle and the last issue day of each block
    check = [pd.Timestamp(x) for x in (v0, "2017-09-20", v1, t0, "2017-11-20", t1)]
    rows = []
    for variant in (f"{lgbm}__conformal", f"{chron}__conformal", f"{base}__conformal"):
        for z in ZONES:
            d = iv[(iv["model"] == variant) & (iv["zone"] == z)].drop(columns=["period", "method", "base_model", "lo_80", "hi_80", "lo_95", "hi_95"])
            # the audit recomputes intervals from the point forecasts: rebuild the unlabelled point forecasts
            pts = fc[(fc["model"] == variant.replace("__conformal", "")) & (fc["zone"] == z)].drop(columns=["period"])
            res = A.conformal_outcome_masking_audit(pts, check)
            res.insert(0, "variant", variant)
            res.insert(1, "zone", z)
            rows.append(res)
    save(pd.concat(rows), "audit_conformal_masking")

    wins = A.conformal_calibration_windows(pd.DatetimeIndex(sorted(fc["issue_time"].unique())))
    save(wins, "audit_conformal_windows")

    rows = []
    for per in ("val", "test"):
        for m in primary:
            for z in ZONES:
                dep = A.error_dependence(fc, m, z, per)
                acf = dep["daily_error_acf_lag1_to_7"]
                d = A.daily_error_table(fc, [m], z, per)
                rows.append({"period": per, "model": m, "zone": z, "acf_lag1": acf[0], "acf_lag2": acf[1], "acf_lag7": acf[6],
                             "corr_same_target_hours": dep["corr_same_target_hours_day2_vs_day1"], "n_shared_target_hours": dep["n_shared_target_hours"],
                             "n_issue_days": len(d), "effective_n_of_daily_abs_error": A.effective_sample_size((d[m] / d["den"]).to_numpy())})
    save(pd.DataFrame(rows), "audit_error_dependence")

    parts = []
    views = {"pooled 1-48": (1, 48), "day 1 only (1-24)": (1, 24), "day 2 only (25-48)": (25, 48)}
    for per in ("val", "test"):
        for m in primary + ["snaive_24", "snaive_168"]:
            for name, st in views.items():
                r = A.model_wape_ci(fc, m, ZONES, per, steps=st, block=7, n_boot=n_boot)
                parts.append(r.assign(view=name))
    save(pd.concat(parts), "audit_wape_views")

    parts = []
    pairs = [(chron, lgbm), (chron, base), (lgbm, base)]
    for per in ("test", "val"):
        for a, b in pairs:
            for name, st in (("pooled 1-48", (1, 48)), ("day 1 only (1-24)", (1, 24))):
                r = A.compare_models(fc, a, b, ZONES, per, steps=st, n_boot=n_boot)
                parts.append(r.assign(period=per, A=a, B=b, view=name))
    save(pd.concat(parts), "audit_model_comparison")

    rows = []
    for (per, variant, z), g in iv[iv["period"].isin(["val", "test"])].groupby(["period", "model", "zone"]):
        for lvl in (80, 95):
            r = A.coverage_block_bootstrap(g, lvl, block=7, n_boot=n_boot)
            rows.append({"period": per, "variant": variant, "zone": z, "nominal_%": lvl, **r})
    save(pd.DataFrame(rows), "audit_interval_coverage")


# --------------------------------------------------------------------------- #
def stage_diagnostics() -> None:
    hourly, sel, fc, iv, primary = context()
    test = fc[(fc["period"] == "test") & fc["model"].isin(primary)].copy()
    val = fc[(fc["period"] == "val") & fc["model"].isin(primary)].copy()
    both = pd.concat([val, test])

    day_err = D.forecast_day_errors(both)
    day_err["period"] = A.period_of(day_err["issue_time"]).to_numpy()
    save(day_err, "diag_forecast_day_errors")
    save(D.level_shape_summary(day_err, ["period", "zone", "model"]).reset_index(), "diag_level_shape_summary")

    save(point_metrics(both.assign(bucket=horizon_bucket(both["h"]).to_numpy()), ["period", "zone", "model", "bucket"]).reset_index(), "diag_by_bucket")
    step = both.groupby(["period", "zone", "model", "h"]).apply(
        lambda g: 100 * np.abs(g.y_true - g.y_pred).sum() / g.y_true.abs().sum(), include_groups=False).rename("WAPE_%").reset_index()
    save(step, "diag_by_step")
    both = both.assign(target_hour=both["target_time"].dt.hour)
    save(D.wape_bias_by(both, ["period", "zone", "model", "target_hour"]).reset_index(), "diag_by_hour")
    both = both.assign(target_date=both["target_time"].dt.normalize())
    save(D.wape_bias_by(both, ["period", "zone", "model", "target_date"]).reset_index(), "diag_by_date")

    # regimes observable at the issue time
    ctx = pd.concat([D.issue_context(hourly, z, pd.DatetimeIndex(sorted(both["issue_time"].unique()))) for z in ZONES])
    ctx["level_regime"] = D.bin_values(ctx["level_ratio"], *D.LEVEL_RATIO_EDGES)
    ctx["shift_regime"] = D.bin_values(ctx["recent_shift_pct"], *D.SHIFT_EDGES)
    save(ctx, "diag_issue_context")
    m = both.merge(ctx[["zone", "issue_time", "level_ratio", "recent_shift_pct", "level_regime", "shift_regime"]], on=["zone", "issue_time"])
    save(D.wape_bias_by(m, ["period", "zone", "model", "level_regime"]).reset_index(), "diag_by_level_regime")
    save(D.wape_bias_by(m, ["period", "zone", "model", "shift_regime"]).reset_index(), "diag_by_shift_regime")

    cal = hourly[["is_weekend", "is_public_holiday"]]
    dtype = pd.Series(np.where(cal["is_public_holiday"], "holiday", np.where(cal["is_weekend"], "weekend", "weekday")), index=cal.index)
    m["day_type"] = dtype.reindex(m["target_time"]).to_numpy()
    save(D.wape_bias_by(m, ["period", "zone", "model", "day_type"]).reset_index(), "diag_by_day_type")
    m["episode"] = D.episode_of(m["target_time"]).to_numpy()
    save(D.wape_bias_by(m[m["period"] == "test"], ["zone", "model", "episode"]).reset_index(), "diag_by_episode")

    edges = D.weather_bins_from_training(hourly)
    w = D.attach_weather(both, hourly, edges)
    out = []
    for c in ("temperature", "humidity", "general_diffuse_flow"):
        t = D.wape_bias_by(w, ["period", "zone", "model", f"{c}_bin"]).reset_index().rename(columns={f"{c}_bin": "bin"})
        t.insert(3, "variable", c)
        out.append(t)
    save(pd.concat(out), "diag_by_weather")
    save(pd.DataFrame({k: pd.Series(v) for k, v in edges.items()}), "diag_weather_edges_training_only")

    # event study of 15-23 November: what each model saw and predicted for day 1
    rows = []
    daily = D.daily_zone_means(hourly, ZONES)
    for z in ZONES:
        tab = build_feature_table(hourly, z, issue_positions=[hourly.index.get_loc(t) for t in pd.date_range("2017-11-08", "2017-11-26")])
        ctx_z = tab[tab["h"] == 1].set_index("issue_time")[["mean_24", "mean_168"]]
        for t in pd.date_range("2017-11-08", "2017-11-26"):
            r = {"zone": z, "date": t, "actual_daily_mean": daily.at[t, z], "mean_24_seen": ctx_z.at[t, "mean_24"], "mean_168_seen": ctx_z.at[t, "mean_168"]}
            for mdl in primary:
                d = test[(test.zone == z) & (test.model == mdl) & (test.issue_time == t) & (test.h <= 24)]
                r[f"forecast_mean__{mdl}"] = d["y_pred"].mean()
            rows.append(r)
    save(pd.DataFrame(rows), "diag_event_study_nov")

    rows = []
    for name, (a, b) in {"10-21 Nov vs the 7 days before": ("2017-11-10", "2017-11-21"), "22-30 Nov vs the 7 days before": ("2017-11-22", "2017-11-30"),
                         "19-21 Nov vs the 7 days before": ("2017-11-19", "2017-11-21"), "28 Aug-3 Sep vs the 7 days before": ("2017-08-28", "2017-09-03")}.items():
        t = D.zone_transfer_check(daily, "zone_3", a, b)
        t.insert(0, "window", name)
        rows.append(t.reset_index().rename(columns={"index": "series"}))
    save(pd.concat(rows), "diag_zone_comovement")

    # peak-hour identifiability
    days = pd.date_range("2017-09-01", "2017-12-30")
    margins = pd.concat([P.actual_peak_margin(hourly, z, days) for z in ZONES])
    margins["period"] = A.period_of(margins["day"]).to_numpy()
    save(margins, "diag_actual_peak_margin")
    pk = P.peak_table(both)
    pk["period"] = A.period_of(pk["issue_time"]).to_numpy()
    save(pk, "diag_peak_table")

    # anomalies flagged in Phase 1 around the event
    interim = ROOT / "data" / "interim" / "tetouan_10min_standardized.csv"     # git-ignored; recreated by notebook 01
    if interim.exists():
        inter = pd.read_csv(interim, parse_dates=["timestamp"]).set_index("timestamp")
        an = inter.loc["2017-11-01":"2017-12-30", ["zone_3_anomaly"]].astype(int).resample("D").sum().rename(columns={"zone_3_anomaly": "zone_3_flagged_10min_points"})
        save(an.reset_index(), "diag_zone3_anomaly_counts")
    else:
        logger.warning("interim 10-minute file not found; skipping the anomaly-count table")


# --------------------------------------------------------------------------- #
def stage_peaks() -> None:
    hourly, sel, fc, iv, primary = context()
    # every day from the first warm-up to the last test issue, INCLUDING the 31 Aug / 31 Oct gap days between blocks
    issues = pd.date_range(config.PERIODS["warmup"][0], config.PERIODS["test"][1], freq="1D")
    th = P.threshold_table(hourly, ZONES, issues)
    save(th, "peak_thresholds")

    fcp = fc[fc["model"].isin(primary) & fc["period"].isin(["val", "test"])]
    ev = P.hour_event_table(fcp, th)
    hm = P.hour_event_metrics(ev, ["period", "policy", "zone", "model"])
    hm["primary_policy"] = hm["policy"].map(lambda p: P.POLICIES[p].primary_for != "")
    save(hm, "peak_hour_events")
    dm = P.day_event_metrics(P.day_event_table(fcp, th), ["period", "zone", "model"])
    save(dm, "peak_day_events")
    save(pd.DataFrame([{"policy": n, "definition": p.describe(), "primary_for": p.primary_for, "min_fraction_of_expected_obs": p.min_fraction} for n, p in P.POLICIES.items()]),
         "peak_policy_definitions")

    pk = P.peak_table(fcp)
    pk["period"] = A.period_of(pk["issue_time"]).to_numpy()
    summ = pk.groupby(["period", "zone", "model"]).apply(lambda g: pd.Series({
        "n_forecast_days": len(g), "peak_MAPE_%": g["peak_err_pct"].abs().mean(), "peak_bias_%": g["peak_err_pct"].mean(),
        "hour_exact_%": 100 * (g["hour_err"] == 0).mean(), "hour_within_1h_%": 100 * (g["hour_err"].abs() <= 1).mean(),
        "mean_regret_%": g["regret_pct"].mean(), "p90_regret_%": g["regret_pct"].quantile(0.9),
        "share_regret_below_1%": 100 * (g["regret_pct"] < 1).mean()}), include_groups=False).reset_index()
    save(summ, "peak_timing_regret")

    # uncertainty-aware alerts: 80 % intervals of every stored variant
    ivp = iv[iv["period"].isin(["val", "test"]) & iv["base_model"].isin(primary + [f"{sel['lgbm_primary']}_qr"])]
    ev_i = ivp.merge(th[th["policy"].isin(P.HOURLY_POLICIES)][["zone", "issue_time", "policy", "threshold"]], on=["zone", "issue_time"])
    ev_i = ev_i.rename(columns={"model": "variant"})
    cal = P.alert_calibration(ev_i, ["period", "policy", "zone", "variant"])
    cal["primary_policy"] = cal["policy"].map(lambda p: P.POLICIES[p].primary_for != "")
    save(cal, "peak_alert_calibration")

    # rolling-threshold vs annual threshold: how many hours exceed each policy per month (actual load)
    rows = []
    for z in ZONES:
        for t in issues:
            day = hourly.loc[t: t + pd.Timedelta("23h"), z]
            for pol in P.HOURLY_POLICIES:
                thr = th[(th.zone == z) & (th.issue_time == t) & (th.policy == pol)]["threshold"].iloc[0]
                rows.append({"zone": z, "date": t, "policy": pol, "threshold": thr, "hours_above": int((day >= thr).sum()) if np.isfinite(thr) else np.nan})
    exc = pd.DataFrame(rows)
    exc["month"] = exc["date"].dt.to_period("M").astype(str)
    save(exc.groupby(["zone", "policy", "month"]).agg(days=("date", "size"), days_with_threshold=("threshold", lambda s: s.notna().sum()),
                                                     hours_above=("hours_above", "sum")).reset_index(), "peak_policy_monthly_exceedances")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["audit", "diagnostics", "peaks"], choices=["audit", "diagnostics", "peaks"])
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    for s in a.stage:
        t0 = time.time()
        logger.info("=== stage %s", s)
        {"audit": lambda: stage_audit(a.n_boot), "diagnostics": stage_diagnostics, "peaks": stage_peaks}[s]()
        logger.info("=== stage %s finished in %.0fs", s, time.time() - t0)


if __name__ == "__main__":
    main()
