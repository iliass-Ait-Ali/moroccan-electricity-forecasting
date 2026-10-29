# Raw data provenance

| Item | Value |
|---|---|
| Dataset | Power Consumption of Tetouan City |
| Repository | UCI Machine Learning Repository, dataset id **849** |
| Page | https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city |
| DOI | 10.24432/C5B034 |
| Archive downloaded from | https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip |
| Metadata downloaded from | https://archive.ics.uci.edu/api/dataset?id=849 |
| Downloaded on | 2026-10-24 |
| File | `Tetuan City power consumption.csv` (4,222,390 bytes, 52,416 data rows + header) |
| SHA-256 | `ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40` |
| Creators | Abdulwahed Salam, Abdelaaziz El Hibaoui |
| Original paper | Salam, A. & El Hibaoui, A. (2018). *Comparison of Machine Learning Algorithms for the Power Consumption Prediction — Case Study of Tetouan City.* 6th International Renewable and Sustainable Energy Conference (IRSEC), IEEE, pp. 1–5. |

The CSV and ZIP are **never modified**. Everything in `data/raw/` except this file is git-ignored; run

```bash
python -m moroccan_energy.data_loader
```

to download it again. The loader refuses to proceed if the checksum above does not match.

`uci_849_metadata.json` is the UCI API response re-serialised as UTF-8 JSON (the content is unchanged).

## What the source does *not* state

Units of any variable, the time zone of the timestamps, the meaning of "general diffuse flows" / "diffuse flows",
the identity or location of the three zones. See the notebook (§3, §5.4) for how each gap is handled.
