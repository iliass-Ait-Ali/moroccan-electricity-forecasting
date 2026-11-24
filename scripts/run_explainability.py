"""M7: explainability tables for the selected LightGBM model (validation block only).

For each zone: fit ``lgbm_S0`` (frozen parameters) once at 2017-09-01 on rows whose target lies before that instant,
then explain its forecasts for the 60 validation issue days. Writes only ``reports/m7/``; no stored forecast, selection or
frozen artefact is read for writing or changed. Light environment, about one minute.

    python scripts/run_explainability.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moroccan_energy import config  # noqa: E402
from moroccan_energy.backtest import eval_rows, training_rows  # noqa: E402
from moroccan_energy.explain import gain_by_family, grouped_permutation_importance, shap_by_family, shap_values  # noqa: E402
from moroccan_energy.features import build_feature_table  # noqa: E402
from moroccan_energy.forecast import selected_lgbm_config  # noqa: E402
from moroccan_energy.models import LGBMDirect  # noqa: E402
from moroccan_energy.preprocessing import load_processed  # noqa: E402

OUT = config.REPORTS_DIR / "m7"
N_REPEATS = 10
SEED = 0


def main() -> None:
    t0 = time.time()
    hourly = load_processed(config.HOURLY_CSV)
    cfg = selected_lgbm_config()
    fit_time = pd.Timestamp(config.PERIODS["val"][0])
    issues = config.issue_days("val")
    perm, shap, gain, info = [], [], [], []
    for z in config.ZONES:
        table = build_feature_table(hourly, z)
        model = LGBMDirect(cfg).fit(training_rows(table, fit_time))
        ev = eval_rows(table, issues)
        perm.append(grouped_permutation_importance(model, ev, n_repeats=N_REPEATS, seed=SEED).assign(zone=z))
        contrib, _ = shap_values(model, ev)
        shap.append(shap_by_family(contrib, ev).assign(zone=z))
        gain.append(gain_by_family(model).assign(zone=z))
        info.append({"zone": z, "fit_time": str(fit_time), "n_train_rows": model.n_train_rows_, "n_eval_rows": len(ev),
                     "n_issue_days": int(ev["issue_time"].nunique())})
        print(f"{z}: fitted on {model.n_train_rows_} rows, explained {len(ev)} validation rows")

    OUT.mkdir(parents=True, exist_ok=True)
    kw = dict(index=False, float_format="%.6f", lineterminator="\n")
    perm = pd.concat(perm, ignore_index=True)
    shap = pd.concat(shap, ignore_index=True)
    gain = pd.concat(gain, ignore_index=True)
    perm.to_csv(OUT / "lgbm_permutation_importance.csv", **kw)
    shap.to_csv(OUT / "lgbm_shap_by_family.csv", **kw)
    gain.to_csv(OUT / "lgbm_gain_by_family.csv", **kw)
    meta = {"model": "lgbm_S0 (frozen parameters, reports/phase2/best_lgbm_params.json)", "block": "validation", "n_repeats": N_REPEATS,
            "seed": SEED, "zones": info, "note": "single fit per zone at the start of validation; the backtest refits weekly"}
    (OUT / "run_info.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\nPermutation importance (WAPE increase, pp), mean over 10 permutations:")
    print(perm.pivot_table(index="family", columns="zone", values="wape_increase_pp").round(3).sort_values("zone_1", ascending=False).to_string())
    print("\nBaseline WAPE of the single-fit model (%):", perm.groupby("zone")["baseline_wape_pct"].first().round(3).to_dict())
    print("\nTreeSHAP share (%), all steps:")
    print(shap[shap["steps"] == "all steps"].pivot_table(index="family", columns="zone", values="share_pct").round(1).to_string())
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
