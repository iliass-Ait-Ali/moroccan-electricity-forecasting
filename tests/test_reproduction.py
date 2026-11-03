"""Tests of the reproduction-check helpers, plus a permanent regression guard: the fit-free seasonal-naive forecasts
recomputed from the hourly data must equal the stored ones exactly."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy.reproduction import compare_forecasts, frozen_mismatches, verdict

ROOT = Path(__file__).resolve().parents[1]


def _frame(n_days=3, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        issue = pd.Timestamp("2017-05-01") + pd.Timedelta(days=d)
        for h in range(1, 49):
            y = 20_000 + 5_000 * np.sin(h / 8) + rng.normal(0, 100)
            rows.append({"zone": "zone_1", "model": "m", "issue_time": issue, "h": h, "target_time": issue + pd.Timedelta(hours=h - 1),
                         "y_true": y, "y_pred": y * 1.02 + shift})
    return pd.DataFrame(rows)


def test_identical_frames_are_reported_identical():
    s = compare_forecasts(_frame(), _frame())
    assert verdict(s, 1e-12) == "IDENTICAL"
    assert s["y_pred"]["share_bit_identical"] == 1.0 and s["wape_diff_pp"] == 0.0 and s["rows_matched"] == 3 * 48


def test_tiny_difference_is_within_a_loose_but_not_a_strict_tolerance():
    new, stored = _frame(), _frame()
    new["y_pred"] = new["y_pred"] * (1 + 1e-8)
    s = compare_forecasts(new, stored)
    assert s["y_pred"]["max_rel_diff"] == pytest.approx(1e-8, rel=1e-3)
    assert verdict(s, 1e-6) == "WITHIN TOLERANCE" and verdict(s, 1e-10) == "DIFFERS"


def test_large_difference_is_reported_and_changes_wape():
    s = compare_forecasts(_frame(shift=500.0), _frame())
    assert verdict(s, 1e-3) == "DIFFERS" and abs(s["wape_diff_pp"]) > 0.1


def test_missing_rows_or_changed_observations_always_differ():
    full = _frame()
    s = compare_forecasts(full[full["h"] <= 47], full)
    assert s["rows_only_stored"] == 3 and verdict(s, 1.0) == "DIFFERS"
    other = full.copy()
    other["y_true"] += 1.0
    assert verdict(compare_forecasts(other, full), 1e-9) == "DIFFERS"
    ulp = full.copy()
    ulp["y_true"] = np.nextafter(ulp["y_true"].to_numpy(), np.inf)  # one-ulp text round-trip noise in the observations
    assert verdict(compare_forecasts(ulp, full), 1e-12) == "WITHIN TOLERANCE"


def test_duplicated_keys_are_rejected():
    f = _frame()
    with pytest.raises(ValueError):
        compare_forecasts(pd.concat([f, f.iloc[:1]]), f)


def test_quantile_columns_are_compared_too():
    new, stored = _frame(), _frame()
    new["q_0.1"], stored["q_0.1"] = stored["y_pred"] * 0.9 * 1.01, stored["y_pred"] * 0.9
    s = compare_forecasts(new, stored, ("y_pred", "q_0.1"))
    assert s["y_pred"]["max_abs_diff"] == 0 and s["q_0.1"]["max_rel_diff"] == pytest.approx(0.01, rel=1e-6)
    assert s["worst_rel_diff"] == pytest.approx(0.01, rel=1e-6)


def test_frozen_manifest_check_detects_a_modified_and_a_missing_file(tmp_path):
    import hashlib

    (tmp_path / "reports" / "phase3a").mkdir(parents=True)
    (tmp_path / "a.txt").write_bytes(b"one")
    (tmp_path / "b.txt").write_bytes(b"two")
    manifest = {"files": {"a.txt": hashlib.sha256(b"one").hexdigest(), "b.txt": hashlib.sha256(b"two").hexdigest(),
                          "c.txt": hashlib.sha256(b"three").hexdigest()}}
    (tmp_path / "reports" / "phase3a" / "frozen_artifacts.json").write_text(json.dumps(manifest))
    assert frozen_mismatches(tmp_path) == ["c.txt"]  # c.txt is missing
    (tmp_path / "b.txt").write_bytes(b"TWO")
    assert frozen_mismatches(tmp_path) == ["b.txt", "c.txt"]


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "forecasts" / "baselines.csv.gz").exists(), reason="stored forecasts not present")
def test_stored_baseline_forecasts_are_reproduced_exactly_from_the_hourly_data():
    from moroccan_energy.backtest import run_baselines
    from moroccan_energy.features import build_feature_table
    from moroccan_energy.preprocessing import load_processed

    hourly = load_processed(ROOT / "data" / "processed" / "tetouan_hourly.csv")
    stored = pd.read_csv(ROOT / "data" / "processed" / "forecasts" / "baselines.csv.gz", parse_dates=["issue_time", "target_time"])
    periods = {"warmup": ("2017-06-01", "2017-08-30"), "val": ("2017-09-01", "2017-10-30"), "test": ("2017-11-01", "2017-12-29")}
    for zone in ("zone_1", "zone_2", "zone_3"):
        table = build_feature_table(hourly, zone)
        for period, (a, b) in periods.items():
            new = run_baselines(table, pd.date_range(a, b, freq="1D"))
            old = stored[(stored["zone"] == zone) & (stored["period"] == period)].drop(columns="period")
            s = compare_forecasts(new, old)
            assert verdict(s, 1e-12) in ("IDENTICAL", "WITHIN TOLERANCE"), (zone, period, s)
            assert s["rows_matched"] == len(old) == len(new)
