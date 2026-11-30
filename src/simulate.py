"""
Simulated cafeteria meal log, calibrated to Babcock (stand-in until real counts arrive).

What is REAL:      the BUSA weekly menu, meal times, the calendar structure, public holidays
                   and the daily weather in Ilishan-Remo (Open-Meteo).
What is ASSUMED:   student numbers, turnout rates and the effects below. Replace them with
                   the survey results / Catering's figures as soon as we have them.

Run:  python -m src.simulate
"""
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src import config as C
from src import weather
from src.academic_calendar import (academic_phase, is_public_holiday, is_week_of_prayer,
                                   session_start, week_of_semester, week_of_session)

# ---- Assumptions (edit these when real numbers are known) ----
BASE_PLAN_STUDENTS = 8200                 # students on a meal plan in term, 2024/25 session
GROWTH = {2022: 0.94, 2023: 0.97, 2024: 1.00, 2025: 1.03, 2026: 1.05}
SHARE_3MEAL = {2022: 0.52, 2023: 0.55, 2024: 0.58, 2025: 0.60, 2026: 0.62}
SPECIAL_DIET = {2022: 140, 2023: 150, 2024: 165, 2025: 175, 2026: 185}
BREAK_STUDENTS = {"mid_year_break": 650, "long_vacation": 1600}
R3 = {"breakfast": 0.68, "lunch": 0.88, "supper": 0.84}   # base turnout, 3-meal plan
R2 = {"breakfast": 0.14, "lunch": 0.80, "supper": 0.72}   # base turnout, 2-meal plan
APPEAL = {"rice": 1.06, "sabbath rice special": 1.12, "beans": 0.94, "swallow": 1.00,
          "cereal & bread": 0.97, "yam & akara": 1.03, "akara & pap": 1.00, "rice & pasta": 1.03,
          "moi-moi & plantain": 0.95, "pasta & swallow": 1.02, "eko & yam": 0.93, "pasta & yam": 1.00}
DAY_EFFECT = {("breakfast", 5): 0.88, ("breakfast", 6): 0.82, ("lunch", 6): 0.96, ("supper", 4): 0.93}
PHASE_EFFECT = {"orientation": {"breakfast": 1.04, "lunch": 1.04, "supper": 1.04},
                "lectures": {"breakfast": 1.00, "lunch": 1.00, "supper": 1.00},
                "exams": {"breakfast": 1.06, "lunch": 0.96, "supper": 1.03},
                "mid_year_break": {"breakfast": 1.05, "lunch": 1.05, "supper": 1.05},
                "long_vacation": {"breakfast": 1.05, "lunch": 1.05, "supper": 1.05}}
RAIN_EFFECT = {"breakfast": 0.93, "lunch": 0.97, "supper": 0.94}
SPECIAL_RATE = {"breakfast": 0.60, "lunch": 0.85, "supper": 0.80}
SLOT_SHARE = {"breakfast": [.35, .30, .22, .13], "lunch": [.18, .34, .30, .18], "supper": [.20, .33, .30, .17]}

# The guesses above are the PRIOR. If the student survey has been analysed (python -m src.survey),
# its estimates replace them; src/survey.py blends each estimate with this prior.
PRIOR = {"three_meal_share": SHARE_3MEAL[max(SHARE_3MEAL)], "special_diet_share": 0.02,
         "r3": dict(R3), "r2": dict(R2), "rain_effect": float(np.mean(list(RAIN_EFFECT.values()))),
         "day_effect": {f"{m}|{d}": v for (m, d), v in DAY_EFFECT.items()},
         "slot_share": {k: list(v) for k, v in SLOT_SHARE.items()}, "appeal": dict(APPEAL)}
CALIBRATION = None       # the survey calibration in use (None = prior guesses only)
SPECIAL_SHARE = None     # share of plan students on the special diet (from the survey)


def _apply_calibration():
    global SHARE_3MEAL, R3, R2, DAY_EFFECT, RAIN_EFFECT, SLOT_SHARE, APPEAL, CALIBRATION, SPECIAL_SHARE
    if not C.CALIBRATION_PATH.exists():
        return
    cal = json.loads(C.CALIBRATION_PATH.read_text())
    SHARE_3MEAL = {k: cal["three_meal_share"] for k in SHARE_3MEAL}
    R3, R2 = cal["r3"], cal["r2"]
    DAY_EFFECT = {**DAY_EFFECT, **{(k.split("|")[0], int(k.split("|")[1])): v for k, v in cal["day_effect"].items()}}
    PHASE_EFFECT["exams"] = {m: cal["exam_effect"] for m in C.MEALS}
    RAIN_EFFECT = {m: cal["rain_effect"] for m in C.MEALS}
    SLOT_SHARE = {m: cal["slot_share"][m] for m in C.MEALS}
    APPEAL = cal["appeal"]
    SPECIAL_SHARE = cal["special_diet_share"]
    CALIBRATION = cal


_apply_calibration()


def _latest(table: dict, session: int):
    return table.get(session, table[max(table)] if session > max(table) else table[min(table)])


def registry_students(d) -> int:
    """Expected students on a meal plan and on campus for date d (what the registry would report)."""
    phase, w, session = academic_phase(d), week_of_session(d), session_start(d).year
    base = BASE_PLAN_STUDENTS * _latest(GROWTH, session)
    if phase in BREAK_STUDENTS:
        return BREAK_STUDENTS[phase]
    if phase == "orientation":
        return int(base * 0.92)
    if phase == "exams" and w in (15, 36):
        return int(base * 0.85)
    return int(base)


def three_meal_share(d) -> float:
    in_session = academic_phase(d) in ("orientation", "lectures", "exams")
    return _latest(SHARE_3MEAL, session_start(d).year) if in_session else 0.60


def special_diet_students(d) -> int:
    phase = academic_phase(d)
    if phase == "mid_year_break":
        return 20
    if phase == "long_vacation":
        return 40
    if SPECIAL_SHARE is not None:
        return max(int(round(SPECIAL_SHARE * registry_students(d))), 1)
    return _latest(SPECIAL_DIET, session_start(d).year)


def simulate(start=C.DATA_START, end=None, seed=C.SEED):
    """Return (clean meal log, slot counts) from start to end (default: yesterday)."""
    end = pd.Timestamp(end or date.today() - timedelta(days=1))
    rng = np.random.default_rng(seed)
    wx = weather.history(start, end)
    wx = {} if wx is None else {r.date: r for r in wx.itertuples()}
    rows, slots, mood, registry = [], [], 0.0, {}
    for d in pd.date_range(start, end, freq="D"):
        dow, phase = d.day_of_week, academic_phase(d)
        session, w, sw = session_start(d).year, week_of_session(d), week_of_semester(d)
        in_session = phase in ("orientation", "lectures", "exams")
        if dow == 0:                                     # unexplained week-to-week "campus mood"
            mood = 0.6 * mood + rng.normal(0, 0.03)
        if (session, w) not in registry:
            registry[(session, w)] = int(registry_students(d) * rng.normal(1, 0.01))
        plan = registry[(session, w)]
        share3, special = three_meal_share(d), special_diet_students(d)
        if d in wx:                                      # REAL weather when available
            rain_mm, temp = float(wx[d].rain_mm), float(wx[d].temperature_c)
            rng.random(); rng.normal()                   # keep the random stream aligned
        else:
            rain_mm = 8.0 if rng.random() < 0.25 else 0.0
            temp = weather.MONTH_TEMP[d.month] + rng.normal(0, 1.3)
        rain = rain_mm >= C.RAIN_THRESHOLD_MM
        event = in_session and rng.random() < 0.04
        holiday, prayer = is_public_holiday(d), is_week_of_prayer(d)
        for meal in C.MEALS:
            main, special_dish, category = C.MENU[meal][dow]
            rate = share3 * R3[meal] + (1 - share3) * R2[meal]
            rate *= APPEAL[category] * DAY_EFFECT.get((meal, dow), 1.0) * PHASE_EFFECT[phase][meal]
            rate *= 1.03 if prayer else 1.0
            rate *= 0.92 if (holiday and in_session) else 1.0
            rate *= 1.05 if (event and meal != "breakfast") else 1.0
            rate *= RAIN_EFFECT[meal] if rain else 1.0
            rate *= 0.97 if (temp >= 29.5 and meal == "lunch") else 1.0
            rate *= (1 - 0.003 * sw) if phase == "lectures" else 1.0
            rate = min(rate * np.exp(mood) * rng.lognormal(0, 0.04), 0.98)
            special_served = int(round(special * SPECIAL_RATE[meal] * rng.lognormal(0, 0.08)))
            served = int(round(rate * (plan - special))) + special_served
            rows.append({"date": d, "meal": meal, "main_dish": main, "special_diet_dish": special_dish,
                         "plan_students": plan, "three_meal_share": share3,
                         "special_diet_students": special, "is_raining": int(rain),
                         "temperature_c": round(temp, 1), "campus_event": int(event),
                         "public_holiday": int(holiday), "plates_served": served,
                         "special_diet_served": special_served})
            share = np.array(SLOT_SHARE[meal], float)
            if meal == "breakfast" and dow == 5:
                share = np.array([.45, .30, .17, .08])      # before Sabbath service
            if meal == "lunch" and dow >= 5:
                share = np.array([.25, .30, .27, .18])      # weekends: no classes
            if meal == "supper" and dow == 4:
                share = np.array([.35, .35, .20, .10])      # before Friday vespers
            if rain:
                share = share * np.array([.85, .95, 1.1, 1.15])
            share = rng.dirichlet(share / share.sum() * 300)
            for slot, s in zip(C.SLOTS[meal], share):
                slots.append({"date": d, "meal": meal, "slot": slot, "arrivals": int(round(served * s))})
    log, slot_counts = pd.DataFrame(rows), pd.DataFrame(slots)

    # The kitchen's current method: last week's turnout for this meal x this week's students + 10 %
    rate = log["plates_served"] / log["plan_students"]
    last_week = rate.groupby([log["meal"], log["date"].dt.day_of_week]).shift(1).fillna(0.7)
    log["plates_prepared"] = (last_week * log["plan_students"] * 1.10).round(-1).astype(int)
    log["leftover_plates"] = (log["plates_prepared"] - log["plates_served"]).clip(lower=0)
    log["sold_out"] = (log["plates_served"] > log["plates_prepared"]).astype(int)
    return log, slot_counts


def make_messy(log, seed=C.SEED):
    """Real spreadsheets are messy: give the cleaning step real problems to fix."""
    rng = np.random.default_rng(seed + 1)
    df = pd.concat([log, log.sample(frac=0.015, random_state=seed)], ignore_index=True)
    df["_order"] = df["date"]
    df = df.astype({"meal": object, "is_raining": object, "date": object})
    n = len(df)

    def pick(frac):
        return rng.random(n) < frac

    variants = {"breakfast": ["Breakfast", "BREAKFAST ", "brkfst"], "lunch": ["Lunch", " lunch", "LUNCH"],
                "supper": ["Supper", "dinner", "SUPPER "]}
    m = pick(0.08)
    df.loc[m, "meal"] = [rng.choice(variants[x]) for x in df.loc[m, "meal"]]
    iso = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    uk = pd.to_datetime(df["date"]).dt.strftime("%d/%m/%Y")
    df["date"] = np.where(pick(0.03), uk, iso)
    m = pick(0.10)
    df.loc[m, "is_raining"] = df.loc[m, "is_raining"].map({1: "Yes", 0: "No"})
    df.loc[pick(0.02), "is_raining"] = np.nan
    df["temperature_c"] = df["temperature_c"].astype(float)
    df.loc[pick(0.03), "temperature_c"] = np.nan
    df.loc[pick(0.005), "temperature_c"] = 999.0
    df["plan_students"] = df["plan_students"].astype(float)
    df.loc[pick(0.01), "plan_students"] = np.nan
    df["plates_served"] = df["plates_served"].astype(float)
    df.loc[pick(0.008), "plates_served"] = np.nan
    m = pick(0.003)
    df.loc[m, "plates_served"] = -df.loc[m, "plates_served"]
    m = pick(0.002)
    df.loc[m, "plates_served"] = df.loc[m, "plates_served"] * 10
    return df.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)


def main():
    log, slot_counts = simulate()
    C.RAW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    make_messy(log).to_csv(C.RAW_LOG_PATH, index=False)
    slot_counts.to_csv(C.SLOT_PATH, index=False)
    print(f"Simulated {log['date'].min().date()} -> {log['date'].max().date()}: "
          f"{len(log):,} meals, {len(slot_counts):,} slots -> {C.RAW_LOG_PATH.parent}")


if __name__ == "__main__":
    main()
