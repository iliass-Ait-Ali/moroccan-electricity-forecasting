import pandas as pd
import pytest
from conftest import RAW_CSV, make_clean_frame, requires_raw_data, write_raw_csv

from moroccan_energy.data_loader import (
    EXPECTED_CSV_SHA256,
    EXPECTED_ROWS,
    RAW_COLUMNS,
    ZONE_COLUMNS,
    DataLoadError,
    load_raw_dataset,
    sha256_of,
    verify_raw_file,
)


def test_load_renames_columns_and_parses_us_dates(tmp_path):
    clean = make_clean_frame(start="2017-01-09 00:00", periods=12)  # 9 Jan: day > 12 is not needed; month-first matters below
    path = write_raw_csv(clean, tmp_path / "x.csv")
    df = load_raw_dataset(path, verify_checksum=False)
    assert list(df.columns) == [c for c in RAW_COLUMNS.values() if c != "timestamp"]
    assert df.index.name == "timestamp"
    assert df.index[0] == pd.Timestamp("2017-01-09 00:00")  # month-first, not 1 Sept
    assert df.index.tz is None
    pd.testing.assert_frame_equal(df, clean, check_freq=False)


def test_month_first_format_is_unambiguous_for_day_le_12(tmp_path):
    clean = make_clean_frame(start="2017-02-03 07:20", periods=3)  # 3 Feb written as 2/3/2017
    df = load_raw_dataset(write_raw_csv(clean, tmp_path / "x.csv"), verify_checksum=False)
    assert df.index[0] == pd.Timestamp("2017-02-03 07:20")


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        load_raw_dataset(tmp_path / "nope.csv", verify_checksum=False)


def test_missing_column_raises(tmp_path):
    path = write_raw_csv(make_clean_frame(periods=5), tmp_path / "x.csv")
    pd.read_csv(path).drop(columns=["Humidity"]).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="Missing expected columns"):
        load_raw_dataset(path, verify_checksum=False)


def test_malformed_timestamp_raises(tmp_path):
    path = write_raw_csv(make_clean_frame(periods=5), tmp_path / "x.csv")
    raw = pd.read_csv(path)
    raw.loc[2, "DateTime"] = "2017-13-45 99:99"
    raw.to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="Timestamps"):
        load_raw_dataset(path, verify_checksum=False)


def test_non_numeric_value_raises(tmp_path):
    path = write_raw_csv(make_clean_frame(periods=5), tmp_path / "x.csv")
    raw = pd.read_csv(path)
    raw["Temperature"] = raw["Temperature"].astype(object)
    raw.loc[1, "Temperature"] = "abc"
    raw.to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="Non-numeric"):
        load_raw_dataset(path, verify_checksum=False)


def test_checksum_mismatch_raises(tmp_path):
    path = write_raw_csv(make_clean_frame(periods=5), tmp_path / "x.csv")
    with pytest.raises(DataLoadError, match="SHA-256 mismatch"):
        verify_raw_file(path)
    assert sha256_of(path) != EXPECTED_CSV_SHA256


@requires_raw_data
def test_real_dataset_matches_published_facts():
    df = load_raw_dataset(RAW_CSV)  # also verifies the pinned checksum
    assert len(df) == EXPECTED_ROWS == 52416
    assert df.shape[1] == 8
    assert df.index.min() == pd.Timestamp("2017-01-01 00:00")
    assert df.index.max() == pd.Timestamp("2017-12-30 23:50")
    assert not df.isna().any().any()
    assert set(ZONE_COLUMNS) <= set(df.columns)
