"""
Academic calendar helpers: turn a date into features known months in advance.

The calendar is a template of Babcock's two-semester session (orientation, lectures, exams,
breaks). Edit the week numbers below to match the official academic calendar.
"""
from datetime import date, timedelta

import pandas as pd

ORIENTATION_WEEKS = range(0, 1)       # week 0 = first week of September
SEM1_LECTURES = range(1, 13)
SEM1_EXAMS = range(13, 16)
MID_YEAR_BREAK = range(16, 19)        # Christmas / New Year
SEM2_LECTURES = range(19, 34)
SEM2_EXAMS = range(34, 37)            # week 37 onwards = long vacation
WEEK_OF_PRAYER = (3, 21)              # third week of each semester (assumption)

# Eid dates follow the lunar calendar, so they are listed by hand (approximate).
EID_HOLIDAYS = {
    date(2022, 7, 9), date(2023, 4, 21), date(2023, 6, 28), date(2024, 4, 10), date(2024, 6, 17),
    date(2025, 3, 31), date(2025, 6, 6), date(2026, 3, 20), date(2026, 5, 27),
    date(2027, 3, 10), date(2027, 5, 17),
}


def _date(d) -> date:
    return pd.Timestamp(d).date()


def session_start(d) -> date:
    """First Monday of September of the academic session containing d."""
    d = _date(d)
    year = d.year if d.month >= 9 else d.year - 1
    first = date(year, 9, 1)
    start = first + timedelta(days=(7 - first.weekday()) % 7)
    return start if d >= start else session_start(date(year, 8, 31))


def week_of_session(d) -> int:
    return (_date(d) - session_start(d)).days // 7


def academic_phase(d) -> str:
    w = week_of_session(d)
    if w in ORIENTATION_WEEKS:
        return "orientation"
    if w in SEM1_LECTURES or w in SEM2_LECTURES:
        return "lectures"
    if w in SEM1_EXAMS or w in SEM2_EXAMS:
        return "exams"
    if w in MID_YEAR_BREAK:
        return "mid_year_break"
    return "long_vacation"


def week_of_semester(d) -> int:
    """0-15 in the first semester, 1-18 in the second, 0 during breaks."""
    w = week_of_session(d)
    if w <= 15:
        return w
    if 19 <= w <= 36:
        return w - 18
    return 0


def is_week_of_prayer(d) -> bool:
    return week_of_session(d) in WEEK_OF_PRAYER


def easter_sunday(y: int) -> date:
    a = y % 19
    b, c = divmod(y, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(y, month, day + 1)


def is_public_holiday(d) -> bool:
    d = _date(d)
    y, e = d.year, easter_sunday(d.year)
    fixed = {date(y, 1, 1), date(y, 5, 1), date(y, 6, 12), date(y, 10, 1), date(y, 12, 25),
             date(y, 12, 26), e - timedelta(days=2), e + timedelta(days=1)}
    return d in fixed or d in EID_HOLIDAYS
