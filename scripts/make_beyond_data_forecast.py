"""M8: one precomputed forecast beyond the end of the data (issued 2017-12-31 00:00, NOT evaluated).

The dataset ends at 2017-12-30 23:00, so the forecast issued at 2017-12-31 00:00 covers 31 Dec 2017 00:00 - 1 Jan 2018 23:00,
hours for which **no observation exists**. It is produced with :func:`moroccan_energy.forecast.forecast` and the three
frozen models; nothing is tuned or selected. Output: ``reports/m8/`` (the dashboard reads it on a separate page).

Needs the heavy environment (PyTorch + chronos-forecasting + cached ``amazon/chronos-2`` weights) for the Chronos-2 rows;
``--skip-chronos`` produces the baseline and LightGBM rows only.

    python scripts/make_beyond_data_forecast.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moroccan_energy import config  # noqa: E402
from moroccan_energy.forecast import forecast  # noqa: E402
from moroccan_energy.preprocessing import load_processed  # noqa: E402

ISSUE = pd.Timestamp("2017-12-31 00:00")
OUT = config.REPORTS_DIR / "m8"


def _v(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-chronos", action="store_true")
    a = ap.parse_args()
    hourly = load_processed(config.HOURLY_CSV)
    if hourly.index[-1] != ISSUE - pd.Timedelta(hours=1):
        raise SystemExit(f"expected the data to end at {ISSUE - pd.Timedelta(hours=1)}, it ends at {hourly.index[-1]}")
    models = ["snaive_mean7", "lgbm_S0"] + ([] if a.skip_chronos else ["chronos2_C1"])
    pipe = None
    if not a.skip_chronos:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from moroccan_energy.chronos_model import load_pipeline
        pipe = load_pipeline()

    parts, reports = [], {}
    for z in config.ZONES:
        for m in models:
            fc = forecast(hourly, z, ISSUE, m, chronos_pipeline=pipe)
            reports[f"{z}/{m}"] = fc.attrs["input_report"]
            parts.append(fc)
            print(f"{z} {m}: mean forecast {fc['y_pred'].mean():,.0f}")
    out = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "beyond_data_forecast.csv", index=False, float_format="%.6f", lineterminator="\n")
    info = {
        "status": "NOT EVALUATED - no observations exist for these hours",
        "issue_time": str(ISSUE),
        "targets": f"{ISSUE} .. {ISSUE + pd.Timedelta(hours=config.HORIZON - 1)}",
        "history_end": str(hourly.index[-1]),
        "models": models,
        "chronos_quantiles": "native 0.025 / 0.1 / 0.5 / 0.9 / 0.975 (C1, 8192-hour context)" if pipe is not None else None,
        "calendar": "31 Dec 2017 is a Sunday (not a holiday); 1 Jan 2018 is a Monday and a public holiday (New Year's Day)",
        "input_reports": reports,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {"python": platform.python_version(), **{p: _v(p) for p in ("numpy", "pandas", "lightgbm", "torch", "chronos-forecasting")}},
    }
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(out)} rows to {OUT}")


if __name__ == "__main__":
    main()
