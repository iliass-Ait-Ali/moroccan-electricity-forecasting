"""M10: audit of the public Moroccan smart-meter dataset (Zenodo 16423697). Audit only: no modelling, no forecasting.

Downloads the four files if they are missing (checksums verified), then writes ``reports/m10/``:
file manifest, time-grid summary, every irregular step, value summary, and daily-profile shifts across the detected
clock changes (with control dates). Light environment, a few seconds after the download (about 14 MB).

    python scripts/audit_smart_meter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moroccan_energy import config  # noqa: E402
from moroccan_energy import smart_meter as SM  # noqa: E402

OUT = config.REPORTS_DIR / "m10"
# Reference dates for the profile-shift test. Civil time in Morocco since Oct 2018: UTC+1, except UTC+0 during Ramadan
# (2023: 19 Mar 03:00 -> 23 Apr 02:00; 2024: 10 Mar 03:00 -> 14 Apr 02:00; IANA tz database, Africa/Casablanca).
REFERENCE_DATES = {
    "2023-03-19 03:00": "civil clock change (Ramadan start, UTC+1 -> UTC+0)",
    "2024-03-10 03:00": "civil clock change (Ramadan start, UTC+1 -> UTC+0)",
    "2023-01-15 00:00": "control (no clock change anywhere)",
    "2023-07-15 00:00": "control (no clock change anywhere)",
    "2023-12-10 00:00": "control (no clock change anywhere)",
}


def main() -> None:
    SM.download()
    manifest, grid, jumps, values, shifts, outages = [], [], [], [], [], []
    for spec in SM.FILES.values():
        df = SM.read_raw(SM.RAW_DIR / spec.name, spec)
        ts = df["timestamp"]
        manifest.append({"city": spec.city, "file": spec.name, "step_min": spec.step_min, "unit_per_source": spec.unit, "zones": df.shape[1] - 1,
                         "bytes": spec.size, "md5": spec.md5, "sha256": spec.sha256, "non_numeric_values": sum(df.attrs["non_numeric"].values())})
        grid.append({"city": spec.city, "version": "as published", **SM.grid_summary(ts, spec.step_min)})
        j = SM.jumps(ts, spec.step_min).assign(city=spec.city, version="as published")
        jumps.append(j)
        if spec.city == "Marrakech":
            fixed, n = SM.redate_midnight(ts)
            grid.append({"city": spec.city, "version": f"midnight re-dated ({n} rows)", **SM.grid_summary(fixed, spec.step_min)})
            jumps.append(SM.jumps(fixed, spec.step_min).assign(city=spec.city, version="midnight re-dated"))
        values.append(SM.value_summary(df, spec.step_min).assign(city=spec.city, unit=spec.unit))
        outages.append(SM.all_zero_runs(df, spec.step_min).assign(city=spec.city))
        if spec.step_min == 10:
            total = df.drop(columns="timestamp").sum(axis=1)
            events = {str(r["to"].floor("h") + pd.Timedelta(hours=1) if r["kind"] == "clock back 1 h" else r["to"].floor("h")):
                      f"file clock: {r['kind']}" for _, r in j[j["kind"].str.startswith("clock")].iterrows()}
            for e, label in {**events, **REFERENCE_DATES}.items():
                shifts.append({"city": spec.city, "label": label,
                               **SM.profile_shift(ts, total, pd.Timestamp(e), days=14, max_lag_min=180, step_min=spec.step_min)})

    OUT.mkdir(parents=True, exist_ok=True)
    kw = dict(index=False, lineterminator="\n")
    pd.DataFrame(manifest).to_csv(OUT / "file_manifest.csv", **kw)
    pd.DataFrame(grid).to_csv(OUT / "time_grid_summary.csv", **kw)
    pd.concat(jumps, ignore_index=True)[["city", "version", "row", "from", "to", "delta_min", "kind"]].to_csv(OUT / "irregular_steps.csv", **kw)
    vs = pd.concat(values, ignore_index=True)
    vs[["city", "unit"] + [c for c in vs.columns if c not in ("city", "unit")]].to_csv(OUT / "value_summary.csv", float_format="%.3f", **kw)
    out = pd.concat(outages, ignore_index=True)[["city", "start", "end", "rows", "hours"]]
    out.to_csv(OUT / "all_zone_zero_runs.csv", **kw)
    sh = pd.DataFrame(shifts).sort_values(["city", "event"])
    sh.to_csv(OUT / "profile_shifts.csv", float_format="%.4f", **kw)

    print(pd.DataFrame(grid).to_string(index=False))
    j = pd.concat(jumps)
    print("\nIrregular steps by kind:\n", j.groupby(["city", "version", "kind"]).size().to_string())
    print("\nRuns in which every zone is exactly 0 (>= 1 h):\n", out.to_string(index=False))
    print("\nProfile shifts:\n", sh[["city", "event", "label", "shift_min", "corr_at_best", "corr_at_zero"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
