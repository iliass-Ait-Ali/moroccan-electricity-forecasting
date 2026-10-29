"""Phase 2 pipeline: baselines, LightGBM, Chronos-2, native + conformal intervals.

Run with the project's virtual environment (it has Chronos-2):

    .venv/Scripts/python scripts/run_phase2.py --stage baselines
    .venv/Scripts/python scripts/run_phase2.py --stage tune
    .venv/Scripts/python scripts/run_phase2.py --stage lgbm            # warm-up + validation only
    .venv/Scripts/python scripts/run_phase2.py --stage chronos         # warm-up + validation only
    .venv/Scripts/python scripts/run_phase2.py --stage select          # picks variants using VALIDATION only
    .venv/Scripts/python scripts/run_phase2.py --stage quantiles
    .venv/Scripts/python scripts/run_phase2.py --stage lgbm chronos quantiles --include-test   # final, once
    .venv/Scripts/python scripts/run_phase2.py --stage intervals

Periods (issue days, 00:00; every forecast covers 48 hourly steps):
    warmup  2017-06-01 .. 2017-08-30   development / calibration history, not reported as the headline result
    val     2017-09-01 .. 2017-10-30   model selection and tuning
    test    2017-11-01 .. 2017-12-29   touched only with --include-test, after selection is frozen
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

from moroccan_energy.backtest import make_blocks, run_baselines, run_lgbm, eval_rows, training_rows  # noqa: E402
from moroccan_energy.features import build_feature_table  # noqa: E402
from moroccan_energy.intervals import intervals_from_quantiles, rolling_conformal  # noqa: E402
from moroccan_energy.metrics import point_metrics  # noqa: E402
from moroccan_energy.models import DEFAULT_PARAMS, LGBMConfig, LGBMDirect  # noqa: E402
from moroccan_energy.preprocessing import load_processed  # noqa: E402

logger = logging.getLogger("phase2")

ZONES = ["zone_1", "zone_2", "zone_3"]
PERIODS = {"warmup": ("2017-06-01", "2017-08-30"), "val": ("2017-09-01", "2017-10-30"), "test": ("2017-11-01", "2017-12-29")}
QUANTILE_LEVELS = (0.025, 0.1, 0.9, 0.975)
OUT = ROOT / "data" / "processed" / "forecasts"
REPORT = ROOT / "reports" / "phase2"


def periods_to_run(include_test: bool) -> list[str]:
    return ["warmup", "val"] + (["test"] if include_test else [])


def load_hourly() -> pd.DataFrame:
    return load_processed(ROOT / "data" / "processed" / "tetouan_hourly.csv")


def issue_index(period: str) -> pd.DatetimeIndex:
    a, b = PERIODS[period]
    return pd.date_range(a, b, freq="1D")


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv.gz", index=False, compression="gzip")
    logger.info("saved %s (%d rows)", name, len(df))


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv.gz", parse_dates=["issue_time", "target_time"])


def best_params() -> dict:
    return json.loads((REPORT / "best_lgbm_params.json").read_text(encoding="utf-8"))


def lgbm_variants() -> dict[str, LGBMConfig]:
    """Configurations compared in Phase 2 (all use the validation-tuned hyper-parameters)."""
    bp = best_params()
    base = dict(objective=bp["objective"], params=bp["params"], train_stride=bp["train_stride"], relative_target=bp["relative_target"])
    return {
        "S0": LGBMConfig(scenario="S0", **base),
        "S1": LGBMConfig(scenario="S1", **base),
        "S2_oracle": LGBMConfig(scenario="S2", **base),
        "S0_noRamadan": LGBMConfig(scenario="S0", use_ramadan=False, **base),
        "S0_flip_target": LGBMConfig(scenario="S0", **{**base, "relative_target": not base["relative_target"]}),
    }


# --------------------------------------------------------------------------- #
def stage_baselines(hourly: pd.DataFrame, include_test: bool) -> None:
    parts = []
    for z in ZONES:
        tab = build_feature_table(hourly, z)
        for p in ["warmup", "val", "test"]:
            parts.append(run_baselines(tab, issue_index(p)).assign(period=p))
    save(pd.concat(parts, ignore_index=True), "baselines")


def stage_tune(hourly: pd.DataFrame, n_trials: int) -> None:
    """Optuna search on the validation block only (single fit before 2017-09-01, then 60 forecasts per zone)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    val_start = pd.Timestamp(PERIODS["val"][0])
    tables = {z: build_feature_table(hourly, z) for z in ZONES}
    val_issues = issue_index("val")
    train = {z: training_rows(t, val_start) for z, t in tables.items()}
    evalr = {z: eval_rows(t, val_issues) for z, t in tables.items()}

    def objective(trial: "optuna.Trial") -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        cfg = LGBMConfig(scenario="S0", relative_target=trial.suggest_categorical("relative_target", [True, False]),
                         objective=trial.suggest_categorical("objective", ["regression", "regression_l1", "huber"]),
                         train_stride=2, params=params)
        wapes = []
        for z in ZONES:
            pred = LGBMDirect(cfg).fit(train[z]).predict(evalr[z])["point"].to_numpy()
            y = evalr[z]["y"].to_numpy()
            wapes.append(np.abs(y - pred).sum() / np.abs(y).sum())
        return float(np.mean(wapes))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    # start from the defaults so that the search cannot do worse than an untuned model
    study.enqueue_trial({**{k: v for k, v in DEFAULT_PARAMS.items() if k not in ("subsample_freq",)}, "relative_target": True, "objective": "regression"})
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    logger.info("tuning done in %.0fs; best mean validation WAPE %.4f", time.time() - t0, study.best_value)
    bp = dict(study.best_params)
    out = {"relative_target": bp.pop("relative_target"), "objective": bp.pop("objective"), "train_stride": 2,
           "params": {**bp, "subsample_freq": 1}, "best_mean_val_wape": study.best_value, "n_trials": n_trials}
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "best_lgbm_params.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    study.trials_dataframe().to_csv(REPORT / "tuning_trials.csv", index=False)


def stage_lgbm(hourly: pd.DataFrame, include_test: bool) -> None:
    variants = lgbm_variants()
    for period in periods_to_run(include_test):
        if include_test and period != "test" and (OUT / f"lgbm_{period}.csv.gz").exists():
            continue  # warm-up / validation were already produced
        issues = issue_index(period)
        blocks = make_blocks(period, issues[0], issues[-1], block_days=7)
        parts = []
        for z in ZONES:
            tab = build_feature_table(hourly, z)
            for alias, cfg in variants.items():
                fc = run_lgbm(tab, cfg, blocks, model_name=f"lgbm_{alias}")
                parts.append(fc.assign(period=period))
        save(pd.concat(parts, ignore_index=True), f"lgbm_{period}")


def stage_select() -> dict:
    """Choose the primary variants from VALIDATION results only and freeze them in selection.json."""
    val = pd.concat([load("baselines").query("period == 'val'"), load("lgbm_val")])
    score = val.groupby("model").apply(lambda g: np.mean([np.abs(x.y_true - x.y_pred).sum() / x.y_true.abs().sum() for _, x in g.groupby("zone")]), include_groups=False)
    out = {"validation_mean_wape": score.sort_values().round(5).to_dict()}
    base = [m for m in score.index if m.startswith("snaive")]
    out["best_baseline"] = min(base, key=score.get)
    out["lgbm_primary"] = min(["lgbm_S0", "lgbm_S1"], key=score.get)
    if (OUT / "chronos_val.csv.gz").exists():
        ch = load("chronos_val")
        cs = ch.groupby("model").apply(lambda g: np.mean([np.abs(x.y_true - x.y_pred).sum() / x.y_true.abs().sum() for _, x in g.groupby("zone")]), include_groups=False)
        out["chronos_validation_mean_wape"] = cs.sort_values().round(5).to_dict()
        out["chronos_primary"] = min(cs.index, key=cs.get)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "selection.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("selection (validation only): %s", json.dumps(out, indent=1))
    return out


def stage_quantiles(hourly: pd.DataFrame, include_test: bool) -> None:
    """Native quantile regression (80 % and 95 % intervals) for the selected LightGBM variant."""
    sel = json.loads((REPORT / "selection.json").read_text(encoding="utf-8"))
    alias = sel["lgbm_primary"].replace("lgbm_", "")
    cfg = lgbm_variants()[alias]
    for period in ["val"] + (["test"] if include_test else []):
        if include_test and period == "val" and (OUT / "lgbm_qr_val.csv.gz").exists():
            continue
        issues = issue_index(period)
        blocks = make_blocks(period, issues[0], issues[-1], block_days=7)
        parts = [run_lgbm(build_feature_table(hourly, z), cfg, blocks, quantiles=QUANTILE_LEVELS, model_name=f"lgbm_{alias}_qr").assign(period=period) for z in ZONES]
        save(pd.concat(parts, ignore_index=True), f"lgbm_qr_{period}")


def stage_chronos(hourly: pd.DataFrame, include_test: bool) -> None:
    from moroccan_energy.chronos_model import MODES, chronos_forecasts, load_pipeline

    pipe = load_pipeline()
    ctx_file = REPORT / "chronos_context.json"
    REPORT.mkdir(parents=True, exist_ok=True)
    if not ctx_file.exists():  # choose the context length on validation, mode C1
        scores = {}
        for ctx in (504, 1008, 2160, 4320, 8192):
            w = []
            for z in ZONES:
                fc = chronos_forecasts(pipe, hourly, z, issue_index("val"), mode="C1", context_hours=ctx)
                w.append(np.abs(fc.y_true - fc.y_pred).sum() / fc.y_true.abs().sum())
            scores[ctx] = float(np.mean(w))
            logger.info("chronos context %d -> mean val WAPE %.4f", ctx, scores[ctx])
        best = min(scores, key=scores.get)
        ctx_file.write_text(json.dumps({"scores": scores, "best_context_hours": best}, indent=2), encoding="utf-8")
    ctx = json.loads(ctx_file.read_text(encoding="utf-8"))["best_context_hours"]
    for period in periods_to_run(include_test):
        if include_test and period != "test" and (OUT / f"chronos_{period}.csv.gz").exists():
            continue
        parts = [chronos_forecasts(pipe, hourly, z, issue_index(period), mode=m, context_hours=ctx).assign(period=period)
                 for z in ZONES for m in MODES]
        save(pd.concat(parts, ignore_index=True), f"chronos_{period}")


def stage_intervals() -> None:
    """Rolling conformal intervals for the selected models, plus native intervals where they exist."""
    sel = json.loads((REPORT / "selection.json").read_text(encoding="utf-8"))
    base = pd.concat([load("baselines")])
    lg = pd.concat([load(f"lgbm_{p}") for p in ("warmup", "val", "test") if (OUT / f"lgbm_{p}.csv.gz").exists()])
    ch = pd.concat([load(f"chronos_{p}") for p in ("warmup", "val", "test") if (OUT / f"chronos_{p}.csv.gz").exists()])
    qr = pd.concat([load(f"lgbm_qr_{p}") for p in ("val", "test") if (OUT / f"lgbm_qr_{p}.csv.gz").exists()])
    chosen = [base[base.model == sel["best_baseline"]], lg[lg.model == sel["lgbm_primary"]], ch[ch.model == sel["chronos_primary"]]]
    parts = []
    for df in chosen:
        for z in ZONES:
            g = df[df.zone == z].drop(columns=[c for c in df.columns if c.startswith("q_")], errors="ignore")
            res = rolling_conformal(g.drop(columns="period"), levels=(80, 95))
            res["model"] = res["model"] + "__conformal"
            parts.append(res)
    for z in ZONES:  # native: Chronos-2 quantiles and LightGBM quantile regression
        c = ch[(ch.model == sel["chronos_primary"]) & (ch.zone == z)].copy()
        c = intervals_from_quantiles(c, {80: ("q_0.1", "q_0.9"), 95: ("q_0.025", "q_0.975")})
        c["model"] = c["model"] + "__native"
        parts.append(c.drop(columns=[x for x in c.columns if x.startswith("q_")] + ["period"]))
        q = qr[qr.zone == z].copy()
        q = intervals_from_quantiles(q, {80: ("q_0.1", "q_0.9"), 95: ("q_0.025", "q_0.975")})
        q["model"] = q["model"] + "__native"
        parts.append(q.drop(columns=[x for x in q.columns if x.startswith("q_")] + ["period"]))
    allp = pd.concat(parts, ignore_index=True)
    periods = pd.Series("warmup", index=allp.index)
    periods[allp["issue_time"] >= PERIODS["val"][0]] = "val"
    periods[allp["issue_time"] >= PERIODS["test"][0]] = "test"
    allp["period"] = periods
    save(allp, "intervals")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", required=True, choices=["baselines", "tune", "lgbm", "select", "quantiles", "chronos", "intervals"])
    ap.add_argument("--include-test", action="store_true", help="also produce the 2017-11-01..2017-12-29 test forecasts (final run only)")
    ap.add_argument("--n-trials", type=int, default=40)
    a = ap.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(REPORT / "run.log", encoding="utf-8")])
    hourly = load_hourly()
    for s in a.stage:
        t0 = time.time()
        logger.info("=== stage %s (include_test=%s)", s, a.include_test)
        if s == "baselines": stage_baselines(hourly, a.include_test)
        elif s == "tune": stage_tune(hourly, a.n_trials)
        elif s == "lgbm": stage_lgbm(hourly, a.include_test)
        elif s == "select": stage_select()
        elif s == "quantiles": stage_quantiles(hourly, a.include_test)
        elif s == "chronos": stage_chronos(hourly, a.include_test)
        elif s == "intervals": stage_intervals()
        logger.info("=== stage %s finished in %.0fs", s, time.time() - t0)


if __name__ == "__main__":
    main()
