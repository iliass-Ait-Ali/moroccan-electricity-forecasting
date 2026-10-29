"""Record SHA-256 hashes of the Phase 2 artefacts that must never change (Phase 3A guard).

The hashes are written to ``reports/phase3a/frozen_artifacts.json`` ONCE, before any Phase 3A analysis,
and ``tests/test_frozen_artifacts.py`` fails if any frozen file is modified later. Re-running this script
refuses to overwrite an existing manifest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase3a" / "frozen_artifacts.json"
FILES = (
    [f"data/processed/forecasts/{n}.csv.gz" for n in (
        "baselines", "chronos_warmup", "chronos_val", "chronos_test", "lgbm_warmup", "lgbm_val", "lgbm_test",
        "lgbm_qr_val", "lgbm_qr_test", "intervals")]
    + ["data/processed/tetouan_hourly.csv", "reports/phase2/selection.json", "reports/phase2/best_lgbm_params.json",
       "reports/phase2/chronos_context.json", "reports/phase2/test_metrics_by_zone.csv", "reports/phase2/test_mean_wape.csv",
       "reports/phase2/test_paired_comparisons.csv", "reports/phase2/peak_metrics.csv", "reports/phase2/interval_metrics.csv"]
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} already exists; the frozen manifest is never overwritten.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {f: sha256(ROOT / f) for f in FILES}
    OUT.write_text(json.dumps({"description": "SHA-256 of Phase 2 artefacts frozen before Phase 3A", "files": manifest}, indent=2), encoding="utf-8")
    print(f"froze {len(manifest)} files -> {OUT}")


if __name__ == "__main__":
    main()
