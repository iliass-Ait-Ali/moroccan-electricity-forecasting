"""Calendar covariates for Morocco, 2017.

Religious dates depend on moon sighting and are announced by the Moroccan Ministry of Habous
and Islamic Affairs; they cannot be computed from a formula, so the 2017 dates are written down
explicitly together with where each was checked. All of these dates are *known in advance* at
forecast time (for 2017 retrospectively, for future years from the official announcement), which
is why they are legitimate forecasting covariates.

Verified on 2026-10-24 (see ``HOLIDAY_SOURCES``):
* Ramadan 1438 began Saturday 27 May 2017 (crescent sighted 26 May) and lasted 30 days; Eid al-Fitr
  (1 Shawwal) was Monday 26 June 2017.
* Eid al-Adha (10 Dhu al-Hijjah 1438) was Friday 1 September 2017.
* 1 Muharram 1439 was Friday 22 September 2017; Eid al-Mawlid was Friday 1 December 2017.
"""

from __future__ import annotations

import pandas as pd

RAMADAN_2017_START = pd.Timestamp("2017-05-27")
RAMADAN_2017_END = pd.Timestamp("2017-06-25")  # last day of fasting (30 days inclusive)

# (date, name, kind) - one row per non-working day
_HOLIDAY_ROWS: list[tuple[str, str, str]] = [
    ("2017-01-01", "New Year's Day", "fixed"),
    ("2017-01-11", "Anniversary of the Independence Manifesto", "fixed"),
    ("2017-05-01", "Labour Day", "fixed"),
    ("2017-06-26", "Eid al-Fitr (day 1)", "religious"),
    ("2017-06-27", "Eid al-Fitr (day 2)", "religious"),
    ("2017-07-30", "Throne Day", "fixed"),
    ("2017-08-14", "Oued Ed-Dahab Day", "fixed"),
    ("2017-08-20", "Revolution of the King and the People", "fixed"),
    ("2017-08-21", "Youth Day", "fixed"),
    ("2017-09-01", "Eid al-Adha (day 1)", "religious"),
    ("2017-09-02", "Eid al-Adha (day 2)", "religious"),
    ("2017-09-22", "Islamic New Year (1 Muharram 1439)", "religious"),
    ("2017-11-06", "Green March Day", "fixed"),
    ("2017-11-18", "Independence Day", "fixed"),
    ("2017-12-01", "Eid al-Mawlid (day 1)", "religious"),
    ("2017-12-02", "Eid al-Mawlid (day 2)", "religious"),
]

HOLIDAYS_2017 = (
    pd.DataFrame(_HOLIDAY_ROWS, columns=["date", "name", "kind"]).assign(date=lambda d: pd.to_datetime(d["date"]))
)

HOLIDAY_SOURCES = {
    "Ramadan start (27 May) and Eid al-Fitr (26 June)": [
        "https://www.bladi.net/ramadan-debut-maroc,48300.html",
        "https://fr.le360.ma/societe/aid-al-fitr-celebre-au-maroc-lundi-26-juin-124893/",
        "https://medias24.com/2017/06/24/officiel-voici-la-date-de-aid-al-fitr-2017/",
    ],
    "Eid al-Adha (1 September)": [
        "https://www.bladi.net/maroc-aid-al-adha-2017,49317.html",
        "https://fr.le360.ma/societe/officiel-voici-la-date-de-celebration-de-laid-al-adha-au-maroc-132301/",
    ],
    "Eid al-Mawlid (1 December) and 1 Muharram (22 September)": [
        "https://www.bladi.net/aid-mawlid-2017-maroc,50132.html",
        "https://medias24.com/MAROC/SOCIETE/167827-Maroc-le-calendrier-des-jours-feries-2017.html",
    ],
    "Fixed-date national holidays": ["https://en.wikipedia.org/wiki/Public_holidays_in_Morocco"],
}

HOLIDAY_CAVEATS = (
    "Second days of Eid al-Fitr, Eid al-Adha and Eid al-Mawlid follow the usual two-day convention; "
    "only the Mawlid two-day block was explicitly confirmed by a 2017 press calendar. "
    "Yennayer (Amazigh New Year, 14 January) became an official holiday only in 2023 and is excluded. "
    "Sources were consulted via web search; the first-hand decrees were not read."
)

# Clock changes in 2017 (UTC offset of Africa/Casablanca; cross-checked against the IANA tz database).
DST_CHANGES_2017 = pd.DataFrame(
    {
        "date": pd.to_datetime(["2017-03-26", "2017-05-21", "2017-07-02", "2017-10-29"]),
        "change": [
            "UTC+0 -> UTC+1 (DST starts)",
            "UTC+1 -> UTC+0 (DST suspended for Ramadan)",
            "UTC+0 -> UTC+1 (DST resumes)",
            "UTC+1 -> UTC+0 (DST ends)",
        ],
    }
)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with calendar columns derived from its (naive) DatetimeIndex.

    Added columns
    -------------
    hour, day_of_week (Mon=0), day_of_year, month, is_weekend (Sat/Sun; Morocco's official
    working week is Monday-Friday), is_public_holiday, holiday_name, is_ramadan, ramadan_day
    (1..30, 0 outside Ramadan).
    """
    out = df.copy()
    idx = out.index
    day = idx.normalize()
    out["hour"] = idx.hour
    out["day_of_week"] = idx.dayofweek
    out["day_of_year"] = idx.dayofyear
    out["month"] = idx.month
    out["is_weekend"] = idx.dayofweek >= 5

    names = HOLIDAYS_2017.set_index("date")["name"]
    out["holiday_name"] = pd.Series(day, index=idx).map(names).fillna("").to_numpy()
    out["is_public_holiday"] = out["holiday_name"] != ""

    in_ramadan = (day >= RAMADAN_2017_START) & (day <= RAMADAN_2017_END)
    out["is_ramadan"] = in_ramadan
    out["ramadan_day"] = ((day - RAMADAN_2017_START).days + 1) * in_ramadan
    out["ramadan_day"] = out["ramadan_day"].astype(int)
    return out


def day_type(df_with_calendar: pd.DataFrame) -> pd.Series:
    """Mutually exclusive day label: 'holiday' > 'weekend' > 'weekday'."""
    d = df_with_calendar
    return pd.Series(
        pd.Categorical(
            ["holiday" if h else "weekend" if w else "weekday" for h, w in zip(d["is_public_holiday"], d["is_weekend"])],
            categories=["weekday", "weekend", "holiday"],
        ),
        index=d.index,
        name="day_type",
    )
