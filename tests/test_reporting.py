"""M4: the all-blocks WAPE summary is computed correctly and agrees with the frozen Phase 2 headline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy.audit import load_forecasts
from moroccan_energy.reporting import mean_of_zones, rank_stability, wape_by_block, wape_pct

ROOT = Path(__file__).resolve().parents[1]


def _toy() -> pd.DataFrame:
    rows = []
    for period, err in (("warmup", 1.0), ("val", 2.0), ("test", 3.0)):
        for zone, scale in (("zone_1", 1.0), ("zone_2", 2.0)):
            for model, k in (("a", 1.0), ("b", 2.0)):
                y = np.full(4, 100.0 * scale)
                rows.append(pd.DataFrame({"period": period, "model": model, "zone": zone, "issue_time": pd.Timestamp("2017-06-01"),
                                          "y_true": y, "y_pred": y + err * k * scale}))
    return pd.concat(rows, ignore_index=True)


def test_wape_pct_formula():
    assert wape_pct([100, 200], [110, 180]) == pytest.approx(100 * 30 / 300)


def test_wape_by_block_and_mean_of_zones_on_toy_data():
    long = wape_by_block(_toy())
    assert len(long) == 3 * 2 * 2 and (long["n_issue_days"] == 1).all()
    wide = mean_of_zones(long)
    assert list(wide.columns) == ["warmup", "val", "test"]
    assert wide.loc["a", "test"] == pytest.approx(3.0) and wide.loc["b", "val"] == pytest.approx(4.0)
    ranks = rank_stability(wide, ["a", "b"])
    assert (ranks.loc["a"] == 1).all() and (ranks.loc["b"] == 2).all()


def test_unknown_models_raise():
    with pytest.raises(ValueError):
        wape_by_block(_toy(), models=["nope"])


def test_test_block_matches_frozen_headline():
    """The secondary table must reproduce the frozen test headline exactly (same files, same formula)."""
    frozen = pd.read_csv(ROOT / "reports" / "phase2" / "test_mean_wape.csv").set_index("model").iloc[:, 0]
    wide = mean_of_zones(wape_by_block(load_forecasts(ROOT), models=list(frozen.index)))
    for model, value in frozen.items():
        assert wide.loc[model, "test"] == pytest.approx(value, rel=1e-12)


def test_validation_block_matches_frozen_selection():
    sel = json.loads((ROOT / "reports" / "phase2" / "selection.json").read_text(encoding="utf-8"))
    scores = {**sel["validation_mean_wape"], **sel["chronos_validation_mean_wape"]}
    wide = mean_of_zones(wape_by_block(load_forecasts(ROOT), models=list(scores)))
    for model, value in scores.items():
        assert wide.loc[model, "val"] / 100 == pytest.approx(value, abs=5e-6)  # selection.json is rounded to 5 decimals


def test_stored_m4_tables_are_current():
    stored = pd.read_csv(ROOT / "reports" / "m4" / "wape_by_block_mean_of_zones.csv", index_col="model")
    wide = mean_of_zones(wape_by_block(load_forecasts(ROOT)))
    pd.testing.assert_frame_equal(stored.sort_index(), wide.sort_index().rename_axis(columns=None), check_exact=False, atol=1e-6, check_names=False)
