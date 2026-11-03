"""Helpers for checking that stored forecasts can be reproduced by the code (nothing here writes any file).

``compare_forecasts`` joins a freshly computed long forecast frame with the stored one on (zone, model, issue_time, h)
and summarises the differences; ``verdict`` turns a summary into IDENTICAL / WITHIN TOLERANCE / DIFFERS with a tolerance
that must be chosen *before* looking at the numbers; ``frozen_mismatches`` re-hashes the frozen Phase 2 artefacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["zone", "model", "issue_time", "h"]
FROZEN_MANIFEST = Path("reports") / "phase3a" / "frozen_artifacts.json"


def compare_forecasts(new: pd.DataFrame, stored: pd.DataFrame, value_cols: tuple[str, ...] = ("y_pred",)) -> dict:
    """Summarise how closely ``new`` reproduces ``stored`` (both long frames with ``y_true`` and the ``value_cols``).

    Differences are absolute and relative to the stored value. WAPE (in %) of both versions is computed against the
    stored ``y_true`` so that the effect on the headline metric is visible (``wape_diff_pp``).
    """
    for name, df in (("new", new), ("stored", stored)):
        if df.duplicated(KEYS).any():
            raise ValueError(f"duplicated keys in the {name} frame")
    m = new.merge(stored, on=KEYS, how="outer", suffixes=("_new", "_stored"), indicator=True)
    both = m[m["_merge"] == "both"]
    out: dict = {
        "rows_new": int(len(new)), "rows_stored": int(len(stored)), "rows_matched": int(len(both)),
        "rows_only_new": int((m["_merge"] == "left_only").sum()), "rows_only_stored": int((m["_merge"] == "right_only").sum()),
        "y_true_max_abs_diff": float((both["y_true_new"] - both["y_true_stored"]).abs().max()) if len(both) else float("nan"),
    }
    yd = (both["y_true_new"] - both["y_true_stored"]).abs() / np.maximum(both["y_true_stored"].abs(), 1e-12)
    out["y_true_max_rel_diff"] = float(yd.max()) if len(both) else float("nan")
    worst = 0.0
    for c in value_cols:
        a, b = both[f"{c}_new"].to_numpy(float), both[f"{c}_stored"].to_numpy(float)
        d = np.abs(a - b)
        rel = d / np.maximum(np.abs(b), 1e-12)
        out[c] = {"max_abs_diff": float(d.max()), "max_rel_diff": float(rel.max()), "mean_rel_diff": float(rel.mean()),
                  "share_bit_identical": float((d == 0).mean())}
        worst = max(worst, float(rel.max()))
    out["worst_rel_diff"] = worst
    y = both["y_true_stored"].to_numpy(float)
    wn = 100 * float(np.abs(y - both["y_pred_new"].to_numpy(float)).sum() / np.abs(y).sum())
    ws = 100 * float(np.abs(y - both["y_pred_stored"].to_numpy(float)).sum() / np.abs(y).sum())
    out.update(wape_new=wn, wape_stored=ws, wape_diff_pp=wn - ws)
    return out


def verdict(summary: dict, rtol: float) -> str:
    """IDENTICAL (every value equal), WITHIN TOLERANCE (worst relative difference <= ``rtol``) or DIFFERS.

    Any unmatched row is DIFFERS whatever the tolerance. The observed ``y_true`` must agree to the same tolerance: it is read from
    the hourly CSV on one side and from a stored CSV on the other, and a text round trip through pandas' default fast float parser
    can move a value by one unit in the last place (about 2e-16 relative), which is not a forecasting difference.
    """
    if summary["rows_matched"] == 0 or summary["rows_only_new"] or summary["rows_only_stored"] or summary["y_true_max_rel_diff"] > rtol:
        return "DIFFERS"
    if summary["worst_rel_diff"] == 0 and summary["y_true_max_abs_diff"] == 0:
        return "IDENTICAL"
    return "WITHIN TOLERANCE" if summary["worst_rel_diff"] <= rtol else "DIFFERS"


def frozen_mismatches(root: Path | str, manifest: Path | str | None = None) -> list[str]:
    """Files of the frozen-artefact manifest whose SHA-256 no longer matches (missing files count as mismatches)."""
    root = Path(root)
    files = json.loads((root / (manifest or FROZEN_MANIFEST)).read_text(encoding="utf-8"))["files"]
    bad = []
    for rel, digest in files.items():
        p = root / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad
