# M10 - audit of the public Moroccan smart-meter dataset (audit only, no modelling) (2026-11-24)

*Written for: a reviewer deciding whether this second Moroccan dataset can extend the Tetouan forecasting study, and what would have to be fixed or clarified first.*

**Verdict.** Usable later for a separate study after documented repairs, but **not comparable with the Tetouan results** and **not ready to model as published**. The ampere/kW units, different cities and years, and an undocumented clock that changes on non-civil dates mean no direct comparison with Tetouan. Exact zeros also encode outages in places. No model was fitted and nothing here changes the Tetouan project.

## 1. Source and integrity

*High-Resolution Load Dataset from Smart Meters Across Various Cities in Morocco*, M. Bensalah, Zenodo record 16423697 (DOI 10.5281/zenodo.16423697), CC BY 4.0. Four CSV files, 13.6 MB in total, downloaded 2026-11-24. **All four MD5 checksums match the values published by Zenodo**; SHA-256 values are recorded in [`data/external/smart_meter_morocco/SOURCE.md`](../data/external/smart_meter_morocco/SOURCE.md) and enforced by `moroccan_energy.smart_meter.verify`. The raw files are git-ignored and not redistributed. Manifest: [`m10/file_manifest.csv`](m10/file_manifest.csv).

| City | Step | Unit (per the record) | Zones | Rows | Published span |
|---|---|---|---|---|---|
| Laayoune | 10 min | A | 5 | 88,890 | 14 Sep 2022 17:10 - 24 May 2024 00:00 |
| Boujdour | 10 min | A | 3 | 88,890 | same |
| Foum Eloued | 10 min | A | 7 | 88,890 | same |
| Marrakech | 30 min | kW | 2 | 17,501 | 9 Jan 2023 10:00 - 9 Jan 2024 00:00 (after re-dating midnights, see 3) |

**Format.** Semicolon-separated. The three 10-minute files use decimal commas and `DD/MM/YYYY HH:MM`. Marrakech uses decimal points, ISO timestamps and **bare CR line endings** (a naive reader sees one line). No missing or non-numeric values in any file; no negative values.

## 2. The 10-minute files: the clock is neither UTC nor Moroccan civil time

Every one of the three files has exactly **12 duplicated and 12 missing stamps**, coming from four one-hour jumps that sit at the same instants in all three cities ([`m10/irregular_steps.csv`](m10/irregular_steps.csv)):

| File clock event | Date | Moroccan civil time on that date (IANA tzdata 2024.2, Africa/Casablanca) |
|---|---|---|
| falls back 1 h (02:50 -> 02:00, hour repeated) | Sun 30 Oct 2022 | no change (UTC+1 all autumn); this is the **EU** date |
| springs forward 1 h (01:50 -> 03:00) | Sun 23 Apr 2023 | springs forward (end of Ramadan) |
| falls back 1 h | Sun 29 Oct 2023 | no change; EU date |
| springs forward 1 h | Sun 14 Apr 2024 | springs forward (end of Ramadan) |
| *no event in the file* | 19 Mar 2023, 10 Mar 2024 | civil clocks **fall back** (start of Ramadan) |

So the timestamps follow a clock that falls back on the last Sunday of October and springs forward after Ramadan. This matches neither UTC nor Morocco's civil time since 2018 (UTC+1, UTC+0 only during Ramadan). It does match **Morocco's pre-2018 rule**: UTC+0 standard time, summer time from the last Sunday of March to the last Sunday of October, suspended during Ramadan. In 2023 and 2024 the last Sunday of March fell inside Ramadan, so summer time would start only at Ramadan's end. This is a **hypothesis consistent with every jump**, not a documented fact. If it is right, the file clock runs **one hour behind civil time from late October until the start of Ramadan** (30 Oct 2022 - 19 Mar 2023 and 29 Oct 2023 - 10 Mar 2024) and agrees with it otherwise.

**Behavioural check** ([`m10/profile_shifts.csv`](m10/profile_shifts.csv)). For each event, the mean daily profile of the city total over the 14 days after it is aligned with the 14 days before it (one day each side excluded, zeros ignored), and the best lag is reported. If people keep civil time while the file clock falls back, the same behaviour is stamped earlier, so the lag is negative.

| Event | Laayoune | Boujdour | Foum Eloued |
|---|---|---|---|
| file falls back, 30 Oct 2022 | **-60 min** (r 0.99) | **-60 min** (r 0.99) | **-60 min** (r 0.98) |
| file falls back, 29 Oct 2023 | -130 min (r 0.995) | -70 min (r 0.97) | -130 min (r 0.92) |
| controls (15 Jan, 15 Jul, 10 Dec 2023) | 0 to +20 min | 0 to +10 min | -50 to 0 min |
| Ramadan boundaries (civil and file events) | r 0.69-0.93, lags -170 to +180 min across the three cities | | |

* **October 2022 is clear.** The shift is exactly one hour in all three cities with the 14-day window, and stays close with 7- and 21-day windows (Laayoune -60 min in all three, Boujdour -50 to -60 min, Foum Eloued -60 to -90 min). Behaviour stayed on civil time while the file clock fell back.
* **October 2023 moves the same way but by more than an hour** in Laayoune and Foum Eloued. The part beyond one hour is unexplained: it may be a seasonal shift in behaviour, or a second, unrecorded clock adjustment. The audit does not resolve it.
* **Ramadan boundaries cannot be tested this way.** The daily profile itself changes shape during Ramadan (correlations fall to 0.69-0.93), so a lag there mixes clock and behaviour.

**Consequence for any future modelling.** Timestamps must be mapped to one continuous clock first: drop or average the repeated October hour, mark the missing April hour, and decide whether to shift the winter periods by one hour. That decision needs confirmation from the data authors.

## 3. Marrakech: three timestamp defects

* **Midnight rows carry the previous day's date.** All 365 `00:00` rows follow `23:30` of the *same* date (e.g. `2023-01-09 23:30` then `2023-01-09 00:00` then `2023-01-10 00:30`), creating 366 backward jumps and 364 apparent 24-hour gaps. Re-dating each such row to the next day (`smart_meter.redate_midnight`, used only to describe the data) leaves a nearly regular grid: 17,501 rows, 6 missing half-hours, 3 duplicates.
* **Off-grid and out-of-order stamps** around 11 Apr 2023 (`12:14`, then `11:14`) and 16 Aug 2023 (`15:40`), a repeated `00:30` on 23 Aug 2023, and gaps of 1-1.5 h on 10 Apr and 23 Aug 2023.
* **No clock-change signature** (a 30-minute series spanning both October and Ramadan dates shows no one-hour jump at 02:00/03:00), so its clock convention is unknown and may differ from the 10-minute files.

## 4. Values

[`m10/value_summary.csv`](m10/value_summary.csv), [`m10/all_zone_zero_runs.csv`](m10/all_zone_zero_runs.csv).

* **Exact zeros, 0.1-1.3 % of rows per zone in the 10-minute files, mostly outages.** In Boujdour and Foum Eloued **every zone is exactly 0 at the same time** in three blocks: 28-29 Jan 2023 (13.7 h, also in Laayoune), 16-17 Jul 2023 (16.2 h) and 31 Mar - 2 Apr 2024 (42.8 h). Simultaneous zeros across all feeders of several cities are very unlikely to be real demand; they should be treated as missing. Foum Eloued zone 4 has a longest zero run of 109 h.
* **Flatlines.** Identical non-zero values repeated for long periods (up to 67 h in Boujdour, 43 h in Laayoune) suggest frozen readings or filled gaps.
* **Spikes.** Some maxima are several times the 99th percentile (Laayoune zone 3: max 716 A vs p99 225 A; zone 2: 533 vs 208), to be flagged before any use.
* **Marrakech zone 2** has a median of 30 kW but a 99th percentile of 382 kW and 129 flatline runs: a very different load type from zone 1 (median 1,178 kW).

## 5. Comparability with the Tetouan study (why no modelling here)

| Aspect | Tetouan (UCI 849) | Smart-meter dataset |
|---|---|---|
| Period | 2017 | Sep 2022 - May 2024 (Marrakech: 2023) |
| Places | 3 zones of Tetouan (north) | Laayoune, Boujdour, Foum Eloued (Saharan south coast), Marrakech |
| Unit | assumed kW (unstated) | **amperes** (3 cities), kW (Marrakech) |
| Clock | continuous ~UTC+1, no clock changes | one-hour jumps on non-civil dates (section 2) |
| Weather | in the file | none |

Amperes measure current, not power. Without the voltage and power factor (not given), the ampere series cannot be converted to kW, so absolute errors and peak magnitudes cannot be compared with Tetouan. WAPE is scale-free and *could* be compared, but only after the clock and outage repairs above, and on different years and climates. **Decision: no modelling in this project.** A follow-up study would need: (1) confirmation of the clock convention and outage encoding from the authors, (2) the repairs above implemented as tested, documented steps, (3) its own frozen protocol, because none of it can reuse the Tetouan test block.

## 6. Reproduce

```bash
python scripts/audit_smart_meter.py        # downloads (checksums verified) and writes reports/m10/; a few seconds after the download
python -m pytest -q tests/test_smart_meter.py
```

Tests: every helper is checked on synthetic data (clock-change vs gap vs repeated-stamp classification, midnight re-dating, grid counts, zero and flatline runs, recovery of a synthetic one-hour clock fall-back and a zero lag at a control date). When the raw files are present, the checksums and the stored grid summary are checked too.
