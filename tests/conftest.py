"""Shared fixtures. Synthetic data is used for unit tests; the real UCI file is used only in the
integration tests, which are skipped when it has not been downloaded."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moroccan_energy.data_loader import CSV_NAME, RAW_COLUMNS, RAW_DIR

RAW_CSV = RAW_DIR / CSV_NAME
requires_raw_data = pytest.mark.skipif(not RAW_CSV.exists(), reason="raw UCI CSV not downloaded")


def make_clean_frame(start="2017-03-01 00:00", periods=6 * 24 * 3, seed=0) -> pd.DataFrame:
    """Synthetic 10-minute frame with the clean column names (naive index)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq="10min", name="timestamp")
    data = {c: rng.uniform(10, 100, periods) for c in RAW_COLUMNS.values() if c != "timestamp"}
    return pd.DataFrame(data, index=idx)


def write_raw_csv(df_clean: pd.DataFrame, path: Path) -> Path:
    """Write ``df_clean`` using the *raw* UCI header and US month-first timestamp format."""
    inverse = {v: k for k, v in RAW_COLUMNS.items()}
    out = df_clean.reset_index().rename(columns=inverse)
    ts = df_clean.index
    out["DateTime"] = [f"{t.month}/{t.day}/{t.year} {t.hour}:{t.minute:02d}" for t in ts]
    out.to_csv(path, index=False)
    return path


@pytest.fixture
def clean_frame() -> pd.DataFrame:
    return make_clean_frame()


def make_hourly_frame(days: int = 70, start: str = "2017-03-01", seed: int = 1) -> pd.DataFrame:
    """Synthetic hourly frame with the columns the Phase 2 code needs (daily + weekly cycle, noise)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="1h", name="timestamp")
    hour, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    base = 30000 + 8000 * np.sin((hour - 14) / 24 * 2 * np.pi) - 1500 * (dow >= 5)
    df = pd.DataFrame({z: base * f + rng.normal(0, 300, len(idx)) for z, f in zip(["zone_1", "zone_2", "zone_3"], [1.0, 0.65, 0.55])}, index=idx)
    df["temperature"] = 18 + 6 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.3, len(idx))
    df["humidity"] = 70 - 10 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, len(idx))
    sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
    df["general_diffuse_flow"] = 600 * sun + rng.uniform(0, 5, len(idx))
    df["diffuse_flow"] = 250 * sun + rng.uniform(0, 5, len(idx))
    df["wind_speed"] = rng.choice([0.08, 4.9], len(idx))
    df["is_ramadan"] = False
    df["ramadan_day"] = 0
    return df


@pytest.fixture
def hourly_frame() -> pd.DataFrame:
    return make_hourly_frame()
