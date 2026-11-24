# Moroccan smart-meter load dataset (audit only, M10)

* **Title:** High-Resolution Load Dataset from Smart Meters Across Various Cities in Morocco
* **Author:** Bensalah, Mouad. Zenodo record 16423697, published 2025-07-25. DOI [10.5281/zenodo.16423697](https://doi.org/10.5281/zenodo.16423697).
  The record links a data article in *Data in Brief* (ScienceDirect PII S2352340925007899; not read for this audit).
* **Licence (Zenodo metadata, read 2026-11-24):** CC BY 4.0. Attribution required.
* **Downloaded:** 2026-11-24 by `python scripts/audit_smart_meter.py` (or `moroccan_energy.smart_meter.download()`), which verifies both checksums.
  The CSV files in this folder are git-ignored and not redistributed.

| File | Bytes | MD5 (published by Zenodo) | SHA-256 (computed on download) | Step | Unit per the record |
|---|---|---|---|---|---|
| Laayoune 10T.csv | 4,465,657 | 1bd3c0747eeff48905930a9dc25dff1d | 1af411221a286e88a3a60e326428e560d692ff7d2e2e6bce495238194035517a | 10 min | A |
| Boujdour 10T.csv | 3,211,779 | cb5a910f6061ba6dcff786cdeb797d2f | 4f3f72ff304cdbd34d0a1c69a920812f8f4451c420603d4f06854bdfd6f7cb4f | 10 min | A |
| Foum Eloued 10T.csv | 5,414,259 | 12625fc80a56294f93ba3b9172e553c0 | 912b8db7ef7d54e1297b9ac773154cb35cd0303868803ce4e600ee0a6db3a1d6 | 10 min | A |
| Marrakech 30T.csv | 488,016 | 2d1cd7ff25586204b290879abf00251d | 934846030fc2788afdf366ff75ec90efb54e14a10bd1519f3e1f2f123a1e4f32 | 30 min | kW |

The record does not state: the time zone or clock convention of the timestamps, whether a stamp marks the start or end of an interval,
whether values are instantaneous or averaged, what a "zone" is (feeder, substation, district), the phase/voltage for the ampere readings,
or how outages are encoded. See `reports/m10_smart_meter_audit.md` for what the files themselves show.
