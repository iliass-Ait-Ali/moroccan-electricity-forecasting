"""Download, verify and load the UCI "Power Consumption of Tetouan City" dataset.

Source: UCI Machine Learning Repository, dataset id 849
(https://archive.ics.uci.edu/dataset/849, DOI 10.24432/C5B034).

The raw files are never modified. ``load_raw_dataset`` only reads them and
returns a typed, renamed copy in memory.

Run ``python -m moroccan_energy.data_loader`` to download the data into
``data/raw`` and verify its checksum.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import display_path

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Paths (always derived from this file, never from the user's machine layout)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
UCI_DATASET_ID = 849
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip"
UCI_METADATA_URL = f"https://archive.ics.uci.edu/api/dataset?id={UCI_DATASET_ID}"
ZIP_NAME = "tetouan_uci849.zip"
CSV_NAME = "Tetuan City power consumption.csv"
METADATA_NAME = "uci_849_metadata.json"
# SHA-256 of the CSV as downloaded on 2026-10-24. A mismatch means the upstream
# file changed (or the download is corrupt) and every downstream number must be re-checked.
EXPECTED_CSV_SHA256 = "ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40"
# UCI metadata reports 52417 instances; the file has 52416 data rows + 1 header line.
EXPECTED_ROWS = 52416

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
# Raw header -> clean name. Note the DOUBLE SPACE in the raw "Zone 2  Power Consumption"
# and "Zone 3  Power Consumption" headers: it is a quirk of the source file and is preserved
# here on purpose so that a changed header is detected instead of silently ignored.
RAW_COLUMNS: dict[str, str] = {
    "DateTime": "timestamp",
    "Temperature": "temperature",
    "Humidity": "humidity",
    "Wind Speed": "wind_speed",
    "general diffuse flows": "general_diffuse_flow",
    "diffuse flows": "diffuse_flow",
    "Zone 1 Power Consumption": "zone_1",
    "Zone 2  Power Consumption": "zone_2",
    "Zone 3  Power Consumption": "zone_3",
}
ZONE_COLUMNS: list[str] = ["zone_1", "zone_2", "zone_3"]
WEATHER_COLUMNS: list[str] = [
    "temperature",
    "humidity",
    "wind_speed",
    "general_diffuse_flow",
    "diffuse_flow",
]
TIMESTAMP_FORMAT = "%m/%d/%Y %H:%M"  # e.g. "1/1/2017 0:00" (US month-first, no zero padding)
NATIVE_FREQ = "10min"

# Units are NOT stated anywhere in the UCI metadata (the `units` field is null for every
# variable). These are the conventional units for such quantities; they are ASSUMPTIONS to be
# confirmed against the original paper (Salam & El Hibaoui, IRSEC 2018).
ASSUMED_UNITS: dict[str, str] = {
    "temperature": "°C",
    "humidity": "%",
    "wind_speed": "m/s",
    "general_diffuse_flow": "W/m² (assumed)",
    "diffuse_flow": "W/m² (assumed)",
    "zone_1": "kW (assumed)",
    "zone_2": "kW (assumed)",
    "zone_3": "kW (assumed)",
}


class DataLoadError(RuntimeError):
    """Raised when the dataset cannot be found, downloaded, verified or parsed."""


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(raw_dir: Path | str = RAW_DIR, force: bool = False, timeout: int = 120) -> Path:
    """Download the UCI archive into ``raw_dir`` and return the CSV path.

    Nothing is downloaded if the CSV already exists (unless ``force``). The archive and the
    UCI metadata JSON are stored next to the CSV for provenance.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / CSV_NAME
    if csv_path.exists() and not force:
        logger.info("Raw CSV already present at %s; skipping download.", display_path(csv_path))
        return csv_path

    zip_path = raw_dir / ZIP_NAME
    try:
        logger.info("Downloading %s", UCI_ZIP_URL)
        urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)  # noqa: S310 - fixed https URL
        with urllib.request.urlopen(UCI_METADATA_URL, timeout=timeout) as resp:  # noqa: S310
            metadata = json.load(resp)
        (raw_dir / METADATA_NAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DataLoadError(f"Could not download dataset {UCI_DATASET_ID} from UCI: {exc}") from exc

    try:
        with zipfile.ZipFile(zip_path) as zf:
            if CSV_NAME not in zf.namelist():
                raise DataLoadError(f"{CSV_NAME!r} not in archive; found {zf.namelist()}")
            # Extract only the expected member, by name (guards against path traversal).
            with zf.open(CSV_NAME) as src, csv_path.open("wb") as dst:
                dst.write(src.read())
    except zipfile.BadZipFile as exc:
        raise DataLoadError(f"Downloaded file is not a valid zip archive: {zip_path}") from exc

    verify_raw_file(csv_path)
    return csv_path


def verify_raw_file(csv_path: Path | str, expected_sha256: str = EXPECTED_CSV_SHA256) -> str:
    """Compare the CSV checksum with the pinned one. Raises ``DataLoadError`` on mismatch."""
    actual = sha256_of(Path(csv_path))
    if actual != expected_sha256:
        raise DataLoadError(
            f"SHA-256 mismatch for {csv_path}: expected {expected_sha256}, got {actual}. "
            "The upstream file has changed or the download is corrupt."
        )
    logger.info("Checksum OK (%s)", actual)
    return actual


def load_raw_dataset(path: Path | str | None = None, verify_checksum: bool = True) -> pd.DataFrame:
    """Read the raw CSV into a DataFrame indexed by a *naive* ``timestamp``.

    * Columns are renamed with :data:`RAW_COLUMNS`.
    * Timestamps are parsed with a strict explicit format; a malformed row raises.
    * No time zone is attached: the source does not state one (see the EDA notebook).
    * No row is dropped, sorted, or filled.

    Parameters
    ----------
    path
        CSV location. Defaults to ``data/raw/<CSV_NAME>`` and downloads it if absent.
    verify_checksum
        Compare against :data:`EXPECTED_CSV_SHA256` (skip for custom/test files).
    """
    if path is None:
        path = download_dataset()
        verify_checksum = True
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"Dataset not found: {path}. Run `python -m moroccan_energy.data_loader`.")
    if verify_checksum:
        verify_raw_file(path)

    try:
        raw = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataLoadError(f"Cannot parse {path}: {exc}") from exc

    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise DataLoadError(f"Missing expected columns {missing}; found {list(raw.columns)}")
    raw = raw[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)

    try:
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], format=TIMESTAMP_FORMAT, errors="raise")
    except (ValueError, TypeError) as exc:
        raise DataLoadError(f"Timestamps do not match format {TIMESTAMP_FORMAT!r}: {exc}") from exc

    numeric = [c for c in raw.columns if c != "timestamp"]
    non_numeric = [c for c in numeric if not pd.api.types.is_numeric_dtype(raw[c])]
    if non_numeric:
        raise DataLoadError(f"Non-numeric values found in columns {non_numeric}")
    raw[numeric] = raw[numeric].astype("float64")

    df = raw.set_index("timestamp")
    logger.info("Loaded %d rows x %d columns from %s (%s -> %s)", *df.shape, path.name,
                df.index.min(), df.index.max())
    return df


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = download_dataset()
    print(f"OK: {out}")
