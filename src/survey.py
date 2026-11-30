"""
Student survey -> the simulation's assumptions ("calibration").

The survey (forms/create_survey.gs) cannot give meal COUNTS, but it measures the behaviour that
produces them: plan types, how often students eat each meal, weekend habits, exam and rain effects,
arrival times and dish preferences. These numbers replace the guesses in src/simulate.py.

Small samples are unreliable, so every estimate is blended with the previous assumption
("prior"), which counts as PRIOR_WEIGHT answers: with 46 answers the survey dominates, and with
only a handful the prior still matters.

    python -m src.survey        (reads data/survey/survey_responses.csv, writes calibration.json)
"""
import json

import numpy as np
import pandas as pd

from src import config as C

SURVEY_PATH = C.SURVEY_PATH
CALIBRATION_PATH = C.CALIBRATION_PATH
PRIOR_WEIGHT = 10

DAYS = {"Never": 0.0, "1-2 days": 1.5, "3-4 days": 3.5, "5-6 days": 5.5, "Every day": 7.0}
SLOT_INDEX = {"First 30 min": 0, "Second 30 min": 1, "Third 30 min": 2, "Last 30 min": 3}
DISHES = {"Rice": "rice", "Beans": "beans", "Swallow": "swallow", "Yam": "yam",
          "Spaghetti": "spaghetti", "Akara": "akara", "Cornflakes": "cornflakes"}
# simulation dish categories -> survey dish types
CATEGORY_DISHES = {"rice": ["rice"], "sabbath rice special": ["rice"], "beans": ["beans"],
                   "swallow": ["swallow"], "cereal & bread": ["cornflakes"], "yam & akara": ["yam", "akara"],
                   "akara & pap": ["akara"], "rice & pasta": ["rice", "spaghetti"],
                   "moi-moi & plantain": ["akara"], "pasta & swallow": ["spaghetti", "swallow"],
                   "eko & yam": ["akara", "yam"], "pasta & yam": ["spaghetti", "yam"]}
EXAM_SIZE = 0.25        # assumption: "more/less often" = about 25 % more/fewer of that student's meals
RAIN_MAX_SKIP = 0.5     # assumption: "very likely to skip" (5) = skips about half of rainy-day meals


def load(path=SURVEY_PATH) -> pd.DataFrame:
    """Read the Google Form export and give the columns short names."""
    raw = pd.read_csv(path)
    out = pd.DataFrame(index=raw.index)
    for col in raw.columns:
        c = col.lower()
        if c.startswith("which meal plan"):
            out["plan"] = raw[col]
        elif "special" in c and "diet" in c:
            out["special"] = raw[col]
        elif "how many days" in c:
            out["days_" + c.split("[")[1].split("]")[0].strip()] = raw[col].map(DAYS)
        elif c.startswith("on saturdays"):
            out["saturday"] = raw[col]
        elif c.startswith("on sundays"):
            out["sunday"] = raw[col]
        elif c.startswith("what time"):
            out["arrive_" + c.split("[")[1].split(" ")[0].strip()] = raw[col]
        elif "exam" in c:
            out["exam"] = raw[col]
        elif "rain" in c:
            out["rain"] = pd.to_numeric(raw[col], errors="coerce")
        elif "how much do you like" in c:
            row = col.split("[")[1]
            key = next((v for k, v in DISHES.items() if row.startswith(k)), None)
            if key:
                out["dish_" + key] = raw[col]
    out["plan"] = out["plan"].astype(str).str.strip()
    return out


def _blend(estimate, n, prior):
    return (estimate * n + prior * PRIOR_WEIGHT) / (n + PRIOR_WEIGHT)


def calibrate(s: pd.DataFrame, prior: dict) -> dict:
    """Return the simulation parameters estimated from the survey (blended with the prior)."""
    on_plan = s[s["plan"].isin(["3 meals a day", "2 meals a day"])]
    n = len(on_plan)
    three = on_plan["plan"] == "3 meals a day"
    cal = {"responses": int(len(s)), "on_meal_plan": int(n), "prior_weight": PRIOR_WEIGHT}
    cal["three_meal_share"] = _blend(float(three.mean()), n, prior["three_meal_share"])
    cal["special_diet_share"] = _blend(float((on_plan["special"] == "Yes").mean()), n, prior["special_diet_share"])

    # Weekend: share of students who eat each meal on Saturday / Sunday
    weekend = {}
    for day in ("saturday", "sunday"):
        answered = on_plan[day].dropna().astype(str)
        weekend[day] = {m: float(answered.str.contains(m.capitalize()).mean()) if len(answered) else np.nan
                        for m in C.MEALS}
        weekend[day]["n"] = int(len(answered))

    # Turnout per meal and plan type. The weekly figure covers 7 days, so take the weekend out
    # to get the weekday base rate:  weekly = (5 * weekday + saturday + sunday) / 7
    r3, r2, day_effect = {}, {}, {}
    for m in C.MEALS:
        weekly_all = on_plan[f"days_{m}"].mean() / 7
        sat, sun = weekend["saturday"][m], weekend["sunday"][m]
        weekday_all = max((7 * weekly_all - sat - sun) / 5, 0.02)
        sat_eff = float(np.clip(sat / weekday_all, 0.3, 1.7))
        sun_eff = float(np.clip(sun / weekday_all, 0.3, 1.7))
        day_effect[f"{m}|5"] = _blend(sat_eff, weekend["saturday"]["n"], prior["day_effect"].get(f"{m}|5", 1.0))
        day_effect[f"{m}|6"] = _blend(sun_eff, weekend["sunday"]["n"], prior["day_effect"].get(f"{m}|6", 1.0))
        scale = 7 / (5 + day_effect[f"{m}|5"] + day_effect[f"{m}|6"])
        for plan, target, mask in (("3", r3, three), ("2", r2, ~three)):
            group = on_plan.loc[mask, f"days_{m}"].dropna()
            est = float(group.mean() / 7 * scale) if len(group) else prior[f"r{plan}"][m]
            target[m] = float(np.clip(_blend(est, len(group), prior[f"r{plan}"][m]), 0.02, 0.98))
    cal["r3"], cal["r2"], cal["day_effect"], cal["weekend_raw"] = r3, r2, day_effect, weekend

    # Exams and rain (same effect for every meal: the survey does not split them by meal)
    exam = on_plan["exam"].dropna()
    exam_eff = 1 + EXAM_SIZE * ((exam == "More often").mean() - (exam == "Less often").mean())
    cal["exam_effect"] = _blend(float(exam_eff), len(exam), 1.0)
    rain = on_plan["rain"].dropna()
    rain_eff = 1 - RAIN_MAX_SKIP * ((rain - 1) / 4).mean()
    cal["rain_effect"] = _blend(float(rain_eff), len(rain), prior["rain_effect"])

    # Arrival times per 30-minute slot (among students who go to that meal)
    slots = {}
    for m in C.MEALS:
        idx = on_plan[f"arrive_{m}"].map(SLOT_INDEX).dropna().astype(int)
        counts = np.bincount(idx, minlength=4).astype(float)
        p = np.array(prior["slot_share"][m], float)
        slots[m] = list(((counts + PRIOR_WEIGHT * p / p.sum()) / (counts.sum() + PRIOR_WEIGHT)).round(4))
        slots[m + "_n"] = int(counts.sum())
    cal["slot_share"] = slots

    # Dish appeal: mean rating among eaters x share who eat it, relative to the average dish
    score, dish_n = {}, {}
    for key in DISHES.values():
        col = on_plan.get(f"dish_{key}")
        if col is None:
            continue
        answered = col.dropna().astype(str)
        eats = answered[answered != "Don't eat it"]
        ratings = pd.to_numeric(eats.str[0], errors="coerce").dropna()
        if len(ratings):
            score[key] = float(ratings.mean() * len(eats) / len(answered))
            dish_n[key] = int(len(answered))
    mean_score = np.mean(list(score.values())) if score else 1.0
    dish_appeal = {k: float(np.clip((v / mean_score) ** 0.5, 0.85, 1.15)) for k, v in score.items()}
    cal["dish_scores"], cal["dish_n"] = score, dish_n
    cal["appeal"] = {cat: _blend(float(np.mean([dish_appeal.get(d, 1.0) for d in dishes])),
                                 min(dish_n.get(d, 0) for d in dishes), prior["appeal"][cat])
                     for cat, dishes in CATEGORY_DISHES.items()}
    return cal


def run(path=SURVEY_PATH) -> dict:
    from src import simulate as S
    cal = calibrate(load(path), S.PRIOR)        # always blend with the original guesses
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(cal, indent=1))
    return cal


if __name__ == "__main__":
    c = run()
    print(json.dumps({k: v for k, v in c.items() if k not in ("weekend_raw",)}, indent=1))
