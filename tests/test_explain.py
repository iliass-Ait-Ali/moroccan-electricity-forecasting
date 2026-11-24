"""M7: feature families are complete and disjoint, the importance methods behave as documented, stored tables are sane."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy.backtest import training_rows
from moroccan_energy.explain import (
    FEATURE_FAMILIES, design_matrix, family_of, gain_by_family, grouped_permutation_importance, shap_by_family, shap_values)
from moroccan_energy.features import build_feature_table, scenario_columns
from moroccan_energy.models import LGBMConfig, LGBMDirect

ROOT = Path(__file__).resolve().parents[1]


def test_every_model_feature_has_exactly_one_family():
    all_cols = [c for cols in FEATURE_FAMILIES.values() for c in cols]
    assert len(all_cols) == len(set(all_cols))                                    # disjoint
    for c in scenario_columns("S0", use_ramadan=True):
        family_of(c)                                                              # complete (raises otherwise)
    with pytest.raises(KeyError):
        family_of("temp_T")                                                       # weather is not in the selected model


@pytest.fixture(scope="module")
def fitted(request):
    from conftest import make_hourly_frame

    h = make_hourly_frame(days=70)
    t = build_feature_table(h, "zone_1")
    cut = pd.Timestamp("2017-04-25")
    cfg = LGBMConfig(scenario="S0", params={"n_estimators": 60, "num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 20}, n_jobs=1)
    model = LGBMDirect(cfg).fit(training_rows(t, cut))
    ev = t[(t["issue_time"] >= cut) & (t["issue_time"].dt.hour == 0)]
    return model, ev


def test_constant_family_has_zero_permutation_importance(fitted):
    model, ev = fitted
    pi = grouped_permutation_importance(model, ev, n_repeats=3, seed=1).set_index("family")
    assert pi.loc["Ramadan", "wape_increase_pp"] == 0.0                         # Ramadan flags are all 0 in the synthetic frame
    assert pi.loc["Same-hour lags (1-7 days back)", "wape_increase_pp"] > 0.5    # the daily cycle is in the lags
    assert np.isclose(pi["baseline_wape_pct"].iloc[0], 100 * np.abs(ev["y"] - model.predict(ev)["point"]).sum() / ev["y"].abs().sum())


def test_permutation_importance_is_reproducible_with_a_seed(fitted):
    model, ev = fitted
    a = grouped_permutation_importance(model, ev, n_repeats=2, seed=7)
    b = grouped_permutation_importance(model, ev, n_repeats=2, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_treeshap_contributions_add_up_to_the_prediction(fitted):
    model, ev = fitted
    contrib, expected = shap_values(model, ev)
    rel = contrib.sum(axis=1).to_numpy() + expected
    np.testing.assert_allclose(rel * ev["scale"].to_numpy(), model.predict(ev)["point"].to_numpy(), rtol=1e-9)
    assert list(contrib.columns) == list(design_matrix(model, ev).columns)


def test_shap_and_gain_shares_sum_to_100(fitted):
    model, ev = fitted
    contrib, _ = shap_values(model, ev)
    s = shap_by_family(contrib, ev)
    assert set(s["steps"]) == {"all steps", "steps 1-6", "steps 7-24", "steps 25-48"}
    assert np.allclose(s.groupby("steps")["share_pct"].sum(), 100)
    assert np.isclose(gain_by_family(model)["gain_share_pct"].sum(), 100)


@pytest.mark.skipif(not (ROOT / "reports" / "m7" / "lgbm_permutation_importance.csv").exists(), reason="M7 tables not generated")
def test_stored_m7_tables_cover_every_zone_and_family():
    p = pd.read_csv(ROOT / "reports" / "m7" / "lgbm_permutation_importance.csv")
    s = pd.read_csv(ROOT / "reports" / "m7" / "lgbm_shap_by_family.csv")
    assert set(p["zone"]) == set(s["zone"]) == {"zone_1", "zone_2", "zone_3"}
    assert set(p["family"]) == set(FEATURE_FAMILIES)
    assert np.allclose(s.groupby(["zone", "steps"])["share_pct"].sum(), 100)
    assert (p[p["family"] == "Ramadan"]["wape_increase_pp"] == 0).all()           # no Ramadan day in validation
