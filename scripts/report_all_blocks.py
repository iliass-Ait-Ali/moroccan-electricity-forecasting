"""M4: WAPE of the stored forecasts over all three backtest blocks (warm-up, validation, test).

Read-only with respect to the frozen Phase 2 artefacts: it reads ``data/processed/forecasts/*.csv.gz`` and writes only
``reports/m4/``. No model is fitted, selected or tuned.

    python scripts/report_all_blocks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moroccan_energy.audit import load_forecasts  # noqa: E402
from moroccan_energy.reporting import BLOCK_ROLES, mean_of_zones, rank_stability, wape_by_block  # noqa: E402

OUT = ROOT / "reports" / "m4"


def main() -> None:
    selection = json.loads((ROOT / "reports" / "phase2" / "selection.json").read_text(encoding="utf-8"))
    primary = [selection["chronos_primary"], selection["lgbm_primary"], selection["best_baseline"]]
    long = wape_by_block(load_forecasts(ROOT))
    wide = mean_of_zones(long)
    ranks = rank_stability(wide, primary)

    OUT.mkdir(parents=True, exist_ok=True)
    # LF line endings on every OS: reports/** is stored byte-for-byte (.gitattributes)
    long.to_csv(OUT / "wape_by_block_zone.csv", index=False, float_format="%.6f", lineterminator="\n")
    wide.to_csv(OUT / "wape_by_block_mean_of_zones.csv", float_format="%.6f", lineterminator="\n")
    ranks.to_csv(OUT / "rank_of_primary_models_by_block.csv", lineterminator="\n")
    (OUT / "block_roles.json").write_text(json.dumps(BLOCK_ROLES, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("Mean-of-zones WAPE % by block (all stored models):")
    print(wide.round(2).sort_values("test").to_string())
    print("\nRank of the three primary models within each block:")
    print(ranks.to_string())


if __name__ == "__main__":
    main()
