"""Reproduction spot check: recompute a subset of the stored Phase 2 forecasts and compare them with the stored files.

READ-ONLY with respect to the project: nothing is written to data/processed/forecasts or to any frozen artefact (the frozen
manifest is verified before and after). The only output is an optional JSON summary given with --out.

    python scripts/check_reproduction.py --stage baselines lgbm            # light environment
    python scripts/check_reproduction.py --stage baselines lgbm chronos    # heavy environment (PyTorch + Chronos-2, GPU recommended)

Stages
    baselines  all three seasonal-naive rules, every period and zone (fit-free: expected to be identical)
    lgbm       the primary LightGBM variant, the first --lgbm-blocks weekly refit blocks of each period, every zone
    chronos    the primary Chronos-2 mode, ALL issue days of each period for each zone, in one call per zone exactly like the
               original run (so batches are identical); needs the weights, which are NOT downloaded by this check if absent

Tolerances (chosen before the first run): baselines 1e-12, LightGBM 1e-6, Chronos-2 1e-3 (relative to the stored value).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_phase2 as P  # noqa: E402  (re-use the exact configuration, periods and variants of the original pipeline)
from moroccan_energy.backtest import make_blocks, run_baselines, run_lgbm  # noqa: E402
from moroccan_energy.features import build_feature_table  # noqa: E402
from moroccan_energy.reproduction import compare_forecasts, frozen_mismatches, verdict  # noqa: E402

logger = logging.getLogger("reproduction")
TOLERANCE = {"baselines": 1e-12, "lgbm": 1e-6, "chronos": 1e-3}
QUANTILE_COLS = ["q_0.025", "q_0.1", "q_0.5", "q_0.9", "q_0.975"]


def _stored(name: str) -> pd.DataFrame:
    return P.load(name)


def _record(stage: str, period: str, zone: str, model: str, new: pd.DataFrame, stored: pd.DataFrame, value_cols=("y_pred",)) -> dict:
    s = compare_forecasts(new, stored, value_cols)
    s.update(stage=stage, period=period, zone=zone, model=model, tolerance=TOLERANCE[stage], verdict=verdict(s, TOLERANCE[stage]))
    logger.info("%-9s %-6s %-7s %-22s rows=%5d  max_rel=%.3e  dWAPE=%+.6f pp  -> %s", stage, period, zone, model, s["rows_matched"],
                s["worst_rel_diff"], s["wape_diff_pp"], s["verdict"])
    return s


def stage_baselines(hourly: pd.DataFrame, periods: list[str], zones: list[str]) -> list[dict]:
    stored = _stored("baselines")
    rows = []
    for z in zones:
        tab = build_feature_table(hourly, z)
        for p in periods:
            new = run_baselines(tab, P.issue_index(p))
            st = stored[(stored["zone"] == z) & (stored["period"] == p)].drop(columns="period")
            for model in sorted(new["model"].unique()):
                rows.append(_record("baselines", p, z, model, new[new["model"] == model], st[st["model"] == model]))
    return rows


def stage_lgbm(hourly: pd.DataFrame, periods: list[str], zones: list[str], n_blocks: int) -> list[dict]:
    sel = json.loads((ROOT / "reports" / "phase2" / "selection.json").read_text(encoding="utf-8"))
    alias = sel["lgbm_primary"].replace("lgbm_", "")
    cfg, name = P.lgbm_variants()[alias], sel["lgbm_primary"]
    rows = []
    for p in periods:
        issues = P.issue_index(p)
        blocks = make_blocks(p, issues[0], issues[-1], block_days=7)[:n_blocks]
        stored = _stored(f"lgbm_{p}")
        for z in zones:
            t0 = time.time()
            new = run_lgbm(build_feature_table(hourly, z), cfg, blocks, model_name=name)
            st = stored[(stored["zone"] == z) & (stored["model"] == name) & stored["issue_time"].isin(new["issue_time"].unique())].drop(columns="period")
            rec = _record("lgbm", p, z, name, new, st)
            rec["blocks"] = [f"{b.refit_time:%Y-%m-%d} ({len(b.issues)} issues)" for b in blocks]
            rec["seconds"] = round(time.time() - t0, 1)
            rows.append(rec)
    return rows


def stage_chronos(hourly: pd.DataFrame, periods: list[str], zones: list[str]) -> list[dict]:
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the cached weights only; never download during a check
    from moroccan_energy.chronos_model import chronos_forecasts, load_pipeline

    sel =json.loads((ROOT / "reports" / "phase2" / "selection.json").read_text(encoding="utf-8"))
    name = sel["chronos_primary"]  # e.g. chronos2_C1_ctx8192
    mode = name.split("_")[1]
    ctx = json.loads((ROOT / "reports" / "phase2" / "chronos_context.json").read_text(encoding="utf-8"))["best_context_hours"]
    pipe = load_pipeline()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for p in periods:
        stored = _stored(f"chronos_{p}")
        for z in zones:
            t0 = time.time()
            new = chronos_forecasts(pipe, hourly, z, P.issue_index(p), mode=mode, context_hours=ctx)
            st = stored[(stored["zone"] == z) & (stored["model"] == name)].drop(columns="period")
            rec = _record("chronos", p, z, name, new, st, ("y_pred", *QUANTILE_COLS))
            rec["device"], rec["seconds"] = device, round(time.time() - t0, 1)
            rows.append(rec)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", default=["baselines", "lgbm"], choices=["baselines", "lgbm", "chronos"])
    ap.add_argument("--periods", nargs="+", default=["warmup", "val", "test"], choices=list(P.PERIODS))
    ap.add_argument("--lgbm-periods", nargs="+", default=["val", "test"], choices=list(P.PERIODS))
    ap.add_argument("--chronos-periods", nargs="+", default=["val", "test"], choices=list(P.PERIODS))
    ap.add_argument("--lgbm-blocks", type=int, default=1, help="number of weekly refit blocks per period (default 1)")
    ap.add_argument("--zones", nargs="+", default=P.ZONES, choices=P.ZONES)
    ap.add_argument("--out", type=Path, help="write the summary JSON here (a path outside data/processed/forecasts)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    if a.out and (P.OUT in a.out.resolve().parents or ROOT / "reports" / "phase2" in a.out.resolve().parents):
        sys.exit("refusing to write the summary into a frozen artefact directory")

    before = frozen_mismatches(ROOT)
    logger.info("frozen artefacts before: %s mismatches", len(before))
    hourly = P.load_hourly()
    results, t0 = [], time.time()
    if "baselines" in a.stage:
        results += stage_baselines(hourly, a.periods, a.zones)
    if "lgbm" in a.stage:
        results += stage_lgbm(hourly, a.lgbm_periods, a.zones, a.lgbm_blocks)
    if "chronos" in a.stage:
        results += stage_chronos(hourly, a.chronos_periods, a.zones)
    after = frozen_mismatches(ROOT)
    logger.info("frozen artefacts after: %s mismatches", len(after))

    import platform
    from importlib import metadata

    env = {"python": platform.python_version(), "platform": platform.platform(), "seconds": round(time.time() - t0)}
    for pkg in ("numpy", "pandas", "lightgbm", "scikit-learn", "torch", "chronos-forecasting"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    counts = pd.Series([r["verdict"] for r in results]).value_counts().to_dict()
    logger.info("verdicts: %s", counts)
    summary = {"environment": env, "frozen_mismatches_before": before, "frozen_mismatches_after": after, "verdict_counts": counts, "results": results}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
        logger.info("summary written to %s", a.out)
    if before or after or counts.get("DIFFERS"):
        sys.exit(1)


if __name__ == "__main__":
    main()
