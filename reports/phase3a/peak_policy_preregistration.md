# Peak-alert policy specification (written BEFORE any alert metric was computed)

*Phase 3A, Task C. This file fixes the primary policies and the reporting rules so that no policy can be selected
retrospectively on the already-inspected November-December 2017 holdout. Its modification time precedes the
first evaluation of any policy; the evaluation code reads the policy definitions from `src/moroccan_energy/peak_decision.py`.*

## Principle

An alert threshold applied at issue time `t` may use **only hourly observations with timestamps before `t`** (the bin
`t - 1h` is the latest). The same threshold is applied to the actual load and to the forecast of the same 48-hour
window, so that "high-load event" means the same thing for both.

## Policies (all computed per zone)

| Name | Definition | Role |
|---|---|---|
| `expanding_p95` | 95th percentile of every hourly value from 2017-01-01 up to `t` (needs >= 28 days) | reference: what Phase 2 did, in an expanding form; known to follow the seasonal level badly |
| **`rolling28_p95`** | 95th percentile of the hourly values of the 28 days before `t` (needs >= 80 % of the 672 hours) | **primary hour-level policy** |
| `rolling7_p95` | same, 7 days (needs >= 80 % of 168 hours) | sensitivity: more adaptive, noisier |
| **`rolling28_dailymax_p80`** | 80th percentile of the daily maxima of the 28 days before `t` (needs >= 21 complete days) | **primary peak-day policy** |

*Why these primaries:* a 28-day window holds enough hours for a stable 95th percentile (the expected number of
exceedances is ~34 hours per window) while being short enough to follow the seasonal level changes that make an
annual percentile useless in this data (Phase 2: no hour above the summer-based P95 in November-December for Zones 1
and 3). The choice was made from these considerations and from the Phase 1 EDA, not from alert results.

## Event definitions and metrics

* **High-load hour:** actual (or forecast) hourly load >= the threshold at issue time.
* **High-load day:** the day's maximum >= the daily-maximum threshold at issue time (forecast days 1 and 2 of a forecast).
* Counts TP / FP / FN (and TN) are always reported. Precision = TP / (TP + FP) is **unavailable** when nothing was
  predicted high; recall = TP / (TP + FN) is **unavailable** when no actual event occurred; F1 is unavailable when
  either is. Unavailable values are shown as "n/a", **never as 0**.
* A zone-period is **assessable** only with at least 20 actual high-load hours (hour-level) or 10 actual high-load days
  (day-level). Otherwise the metrics are reported as unavailable ("insufficient events"), whatever the model does.
* Uncertainty-based alert levels use the 80 % prediction interval `[lo, hi]` of the forecast hour:
  **Confident alert** `lo >= threshold`; **Watch** `lo < threshold <= hi`; **Clear** `hi < threshold`. For each level
  the observed event frequency is reported with a Wilson 95 % interval and compared with the frequency expected if the
  interval were calibrated (Confident >= ~90 %, Clear <= ~10 %, one-sided from a central 80 % interval).

## Reporting rules

* Validation and test blocks are both reported; **neither is used to choose among policies**. All four policies are
  shown, the two primaries are marked.
* No policy, window or percentile is changed after seeing alert results.
* Everything is descriptive; none of it is a validated operational alert system.
