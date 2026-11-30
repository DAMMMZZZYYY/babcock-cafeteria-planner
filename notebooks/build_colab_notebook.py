"""Builds the self-contained Colab notebook: notebooks/babcock_meal_demand_colab.ipynb"""
import json
import sys
from pathlib import Path

import pandas as pd   # only used to embed the survey answers (data/survey/survey_responses.csv)

OUT = Path(sys.argv[1])
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


# =============================================================================
md(r"""
# Babcock Campus Meal Demand Forecasting
**BU-CSC 325 Introduction to Machine Learning · Group project**

**Problem.** The cafeteria cooks roughly the same amount every week. On quiet days food is thrown away; on busy
days students queue for a long time or go unserved. We are building a **planning system for the campus
kitchen** that answers three questions for every meal:

| Question | ML task | What our model gives |
|---|---|---|
| How many plates will be eaten? | Regression | a forecast of plates (main menu + special diet) |
| How many plates should we cook? | Quantile / newsvendor decision | a cook quantity that balances waste against shortages |
| How many serving lines should we open? | Classification | a busy level (Low / Medium / High) for every 30-minute slot → serving lines |

**How the model works.** We give it past meals as rows of *facts known in advance* (date, meal, academic
calendar, weather, number of students on a meal plan, last week's turnout) together with *what actually
happened* (plates served). It learns the pattern and applies it to future meals.

**Key design choices (from our research brief):**
1. We predict the **turnout rate** = plates served ÷ students on a meal plan, then multiply back. Babcock
   students prepay for 2- or 3-meal plans and cannot cook in the halls, so the question is *how many of the
   students entitled to eat will turn up*.
2. **Time-based** train/test split (train on the past, test on the future).
3. Models from the course (Linear, Ridge, Decision Tree, Random Forest, Logistic Regression, KNN, SVM) plus
   **gradient boosting**, which most published canteen studies found to work best.
4. **How much to cook** is chosen with the *newsvendor* rule: the forecast plus a buffer learned from the
   model's errors on unseen weeks (compared with a gradient-boosting quantile model).

> **About the data.** We could not get the cafeteria's own records, so we combined two things.
> (1) **A real survey of 46 Babcock students** (Section 1.3) measured how often students actually eat each meal,
> their weekend habits, exam and rain effects, arrival times and dish preferences. (2) A **simulation** of three
> academic sessions (Sept 2022 to July 2025) uses those survey numbers, the real BUSA weekly menu, Babcock's meal
> times and meal plans, Sabbath and vespers, and the academic calendar to generate a realistic meal log. The meal
> *counts* are therefore simulated, but the behaviour behind them comes from real students. If real counts become
> available, set `USE_REAL_DATA = True`.

*To run in Google Colab: File → Upload notebook, then Runtime → Run all (about 3–5 minutes). No installs needed.*
""")

md("## 0. Setup")
code(r"""
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_pinball_loss, mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import sklearn

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 40)

# ---- Settings (change these, not the code below) ----
SEED = 42                          # reproducible simulation and models
START, END = "2022-09-05", "2025-07-31"
TEST_START = "2025-02-01"          # everything from here on is the untouched test period
USE_REAL_DATA = False              # True once we have the cafeteria's real meal log
REAL_DATA_PATH = "data/raw_meal_log.csv"
WASTE_COST = 700                   # naira of ingredients lost per plate cooked but not eaten (assumption)
SHORTAGE_COST = 1000               # naira cost per student left unserved (assumption)

# Colours used in every chart: actual = blue, model = orange, current practice = aqua
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#c3c2b7"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e1e0d9", "axes.axisbelow": True, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})
Path("data").mkdir(exist_ok=True)
print("pandas", pd.__version__, "| scikit-learn", sklearn.__version__)
""")

# =============================================================================
md(r"""
## 1. The data

### 1.1 What the model needs (what we will collect for real)

| Data | Example columns | Source | Known before the meal? |
|---|---|---|---|
| **Plates served (target)** | date, meal, plates served, special-diet plates | ticket/ID scans or a tally counter at the serving line | no (it is the target) |
| Plates cooked, leftovers, sold out | plates prepared, leftover plates, sold out | kitchen production sheet | **no: evaluation only (leakage)** |
| Students on a meal plan | students on plan this week, share on the 3-meal plan, special-diet list | registry / bursary / dietician | yes |
| Menu | main dish, special-diet dish | BUSA weekly meal plan | yes |
| Calendar | academic phase, week of semester, Sabbath, Friday vespers, Week of Prayer, public holidays | academic calendar, chaplaincy | yes |
| Weather | rain, temperature | weather forecast (Open-Meteo archive for history) | yes |
| Arrivals per 30-min slot | slot, arrivals | tally counter / scans with timestamps | no (target of the crowd model) |

### 1.2 Our first guesses (the *prior*, before the survey)
In Section 1.3 the survey replaces most of these; each survey estimate is blended with the guess, which counts
as 10 answers.

| Assumption | Value used |
|---|---|
| Students on a meal plan during term | about 8,200 (2024/25); fewer in earlier sessions |
| During breaks | about 650 (mid-year break), 1,600 (long vacation / summer session) |
| Share on the 3-meal plan | 52 % → 58 % across sessions; 2-meal students mostly skip breakfast |
| Base turnout, 3-meal plan | breakfast 68 %, lunch 88 %, supper 84 % |
| Base turnout, 2-meal plan | breakfast 14 %, lunch 80 %, supper 72 % |
| Menu | the real BUSA weekly rotation: the same dishes every week (rice days are more popular than beans days) |
| Sabbath (Saturday) | breakfast lower (morning service), lunch is the special Sabbath meal |
| Friday supper | slightly lower and earlier (vespers) |
| Exams | breakfast up (early papers), lunch down |
| Rain | fewer students walk to the cafeteria, especially at breakfast and supper |
| Unexplained variation | a slowly drifting weekly "campus mood" plus day-to-day noise |
| Kitchen's current method | cook last week's turnout for the same meal × this week's students + 10 % |
""")

code(r"""
# ---------- Academic calendar helpers ----------
def session_start(d):
    # First Monday of September of the academic session that contains date d
    d = pd.Timestamp(d).date()
    year = d.year if d.month >= 9 else d.year - 1
    first = date(year, 9, 1)
    start = first + timedelta(days=(7 - first.weekday()) % 7)
    return start if d >= start else session_start(date(year, 8, 31))

def week_of_session(d):
    return (pd.Timestamp(d).date() - session_start(d)).days // 7

def academic_phase(d):
    w = week_of_session(d)
    if w == 0:
        return "orientation"
    if 1 <= w <= 12 or 19 <= w <= 33:
        return "lectures"
    if 13 <= w <= 15 or 34 <= w <= 36:
        return "exams"
    if 16 <= w <= 18:
        return "mid_year_break"
    return "long_vacation"

def week_of_semester(d):
    w = week_of_session(d)
    if w <= 15:
        return w            # first semester: weeks 0-15
    if 19 <= w <= 36:
        return w - 18       # second semester: weeks 1-18
    return 0                # breaks

def is_week_of_prayer(d):
    return week_of_session(d) in (3, 21)   # third week of each semester (assumption)

def easter_sunday(y):
    a = y % 19; b, c = divmod(y, 100); d, e = divmod(b, 4); f = (b + 8) // 25
    g = (b - f + 1) // 3; h = (19 * a + b - d - g + 15) % 30; i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7; m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(y, month, day + 1)

EID = {date(2022, 7, 9), date(2023, 4, 21), date(2023, 6, 28), date(2024, 4, 10),
       date(2024, 6, 17), date(2025, 3, 31), date(2025, 6, 6), date(2026, 3, 20), date(2026, 5, 27)}

def is_public_holiday(d):
    d = pd.Timestamp(d).date(); y = d.year; e = easter_sunday(y)
    fixed = {date(y, 1, 1), date(y, 5, 1), date(y, 6, 12), date(y, 10, 1), date(y, 12, 25),
             date(y, 12, 26), e - timedelta(days=2), e + timedelta(days=1)}
    return d in fixed or d in EID

print(academic_phase("2024-12-09"), week_of_semester("2024-12-09"), is_public_holiday("2025-04-21"))
""")

code(r"""
# ---------- The real BUSA weekly menu (Main Menu, Special Diet, dish category) ----------
# Monday = 0 ... Sunday = 6. The category groups similar dishes for the model.
MENU = {
 "breakfast": {
  6: ("Boiled yam & garden egg stew, akara with pap/oat/custard", "Oatmeal Tombrown with milk & moi-moi", "yam & akara"),
  0: ("Cornflakes, bread, milk & granola (take-away)", "Wheat bread, cornflakes, Golden Morn & skimmed milk", "cereal & bread"),
  1: ("Fried yam & egg sauce, akara, moi-moi with pap/oat/custard", "Oatmeal Tombrown with milk & moi-moi", "yam & akara"),
  2: ("Cornflakes, Golden Morn, bread, milk, Peak Choco (take-away)", "Wheat bread, cornflakes, Golden Morn & skimmed milk", "cereal & bread"),
  3: ("Akara, moi-moi with pap/oat/custard", "Oatmeal Tombrown with milk & moi-moi", "akara & pap"),
  4: ("Cornflakes, Golden Morn, bread, milk (take-away)", "Wheat bread, cornflakes, Golden Morn & skimmed milk", "cereal & bread"),
  5: ("Cornflakes, Golden Morn, bread, milk, boiled egg (take-away)", "Wheat bread, cornflakes, Golden Morn & skimmed milk", "cereal & bread"),
 },
 "lunch": {
  6: ("Porridge beans / plain beans with stew, garri, bread", "Beans with boiled plantain / brown rice", "beans"),
  0: ("White rice & stew / gbadun with tofu, fried rice", "Brown rice, steamed carrot, green peas & moi-moi", "rice"),
  1: ("Poundo yam, eba, amala with bitter leaf, okro, efo riro", "Plantain amala with vegetables, Irish potatoes", "swallow"),
  2: ("Porridge & plain beans, yam pottage with vegetables", "Beans with boiled plantain / brown rice", "beans"),
  3: ("Eba / semovita / amala with melon, ogbono / okro soup", "Plantain amala with vegetables, Irish potatoes", "swallow"),
  4: ("Porridge / plain beans with stew, fried plantain, garri", "Beans with boiled plantain / brown rice", "beans"),
  5: ("Jollof rice, white rice with gbadun stew, tofu, cake & zobo", "Beans with boiled plantain / brown rice", "sabbath rice special"),
 },
 "supper": {
  6: ("White rice, jollof spaghetti, stew, boiled yam, vegetarian loaf", "Rice & beans with steamed vegetables", "rice & pasta"),
  0: ("Moi-moi & garri, sweet potatoes, plantain, egg sauce", "Cocoyam / unripe plantain porridge, Irish potatoes", "moi-moi & plantain"),
  1: ("White rice, rice & beans, stew, steamed vegetables, tofu", "Rice & beans with steamed vegetables", "rice"),
  2: ("Jollof / white spaghetti with egg, poundo / eba with melon", "Boiled Irish potatoes / unripe plantain", "pasta & swallow"),
  3: ("Jollof rice / fried rice with tofu & steamed vegetables", "Jollof rice with vegetables / plantain porridge", "rice"),
  4: ("Eko with moi-moi or efo riro, boiled yam, yam pottage", "Pap with moi-moi or vegetables", "eko & yam"),
  5: ("Spaghetti / fried yam, fried potato with egg, chocolate drink", "Water yam, unripe plantain porridge", "pasta & yam"),
 },
}
DISH_CATEGORY = {main: cat for meal in MENU.values() for (main, _, cat) in meal.values()}
MEALS = ["breakfast", "lunch", "supper"]
SLOTS = {"breakfast": ["08:00", "08:30", "09:00", "09:30"],
         "lunch": ["12:00", "12:30", "13:00", "13:30"],
         "supper": ["17:00", "17:30", "18:00", "18:30"]}
pd.DataFrame([(m, d, v[0], v[2]) for m, days in MENU.items() for d, v in sorted(days.items())],
             columns=["meal", "weekday (0=Mon)", "main menu", "category"]).head(7)
""")

code(r"""
# ---------- Simulation of the cafeteria's meal log ----------
GROWTH = {2022: 0.94, 2023: 0.97, 2024: 1.00}          # students on a plan, relative to 2024/25
SHARE_3MEAL = {2022: 0.52, 2023: 0.55, 2024: 0.58}
SPECIAL_DIET = {2022: 140, 2023: 150, 2024: 165}
R3 = {"breakfast": 0.68, "lunch": 0.88, "supper": 0.84}  # base turnout, 3-meal plan
R2 = {"breakfast": 0.14, "lunch": 0.80, "supper": 0.72}  # base turnout, 2-meal plan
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
RAIN_PROB = {1: .05, 2: .10, 3: .25, 4: .40, 5: .50, 6: .60, 7: .55, 8: .40, 9: .55, 10: .45, 11: .15, 12: .05}
MONTH_TEMP = {1: 28.0, 2: 29.0, 3: 29.0, 4: 28.5, 5: 27.5, 6: 26.5, 7: 25.5, 8: 25.5,
              9: 26.0, 10: 26.8, 11: 27.8, 12: 27.8}
SLOT_SHARE = {"breakfast": [.35, .30, .22, .13], "lunch": [.18, .34, .30, .18], "supper": [.20, .33, .30, .17]}


def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    rows, slots, mood, registry = [], [], 0.0, {}
    for d in pd.date_range(START, END, freq="D"):
        dow, phase = d.day_of_week, academic_phase(d)
        session, w, sw = session_start(d).year, week_of_session(d), week_of_semester(d)
        in_session = phase in ("orientation", "lectures", "exams")
        if dow == 0:                                   # the unexplained "campus mood" drifts week to week
            mood = 0.6 * mood + rng.normal(0, 0.03)
        if (session, w) not in registry:               # registry numbers change weekly
            base = 8200 * GROWTH[session]
            plan = {"mid_year_break": 650, "long_vacation": 1600}.get(phase, base)
            if phase == "orientation":
                plan = base * 0.92                     # late arrivals
            if phase == "exams" and w in (15, 36):
                plan = base * 0.85                     # students leave as papers finish
            registry[(session, w)] = int(plan * rng.normal(1, 0.01))
        plan = registry[(session, w)]
        share3 = SHARE_3MEAL[session] if in_session else 0.60
        special = SPECIAL_DIET[session] if in_session else (20 if phase == "mid_year_break" else 40)
        rain = rng.random() < RAIN_PROB[d.month]
        temp = MONTH_TEMP[d.month] + rng.normal(0, 1.3) - (1.6 if rain else 0)
        event = in_session and rng.random() < 0.04
        holiday = is_public_holiday(d)
        prayer = is_week_of_prayer(d)
        for meal in MEALS:
            main, special_dish, category = MENU[meal][dow]
            rate = share3 * R3[meal] + (1 - share3) * R2[meal]
            rate *= APPEAL[category] * DAY_EFFECT.get((meal, dow), 1.0) * PHASE_EFFECT[phase][meal]
            rate *= 1.03 if prayer else 1.0
            rate *= 0.92 if (holiday and in_session) else 1.0
            rate *= 1.05 if (event and meal != "breakfast") else 1.0
            rate *= RAIN_EFFECT[meal] if rain else 1.0
            rate *= 0.97 if (temp > 31 and meal == "lunch") else 1.0
            rate *= (1 - 0.003 * sw) if phase == "lectures" else 1.0   # food fatigue over a semester
            rate = min(rate * np.exp(mood) * rng.lognormal(0, 0.04), 0.98)
            special_served = int(round(special * SPECIAL_RATE[meal] * rng.lognormal(0, 0.08)))
            served = int(round(rate * (plan - special))) + special_served
            rows.append({"date": d, "meal": meal, "main_dish": main, "special_diet_dish": special_dish,
                         "plan_students": plan, "three_meal_share": share3,
                         "special_diet_students": special, "is_raining": int(rain),
                         "temperature_c": round(temp, 1), "campus_event": int(event),
                         "public_holiday": int(holiday), "plates_served": served,
                         "special_diet_served": special_served})
            # arrivals per 30-minute slot (what a tally counter would record)
            share = np.array(SLOT_SHARE[meal], float)
            if meal == "breakfast" and dow == 5:
                share = np.array([.45, .30, .17, .08])     # eat early before Sabbath service
            if meal == "lunch" and dow >= 5:
                share = np.array([.25, .30, .27, .18])     # no classes: more spread out
            if meal == "supper" and dow == 4:
                share = np.array([.35, .35, .20, .10])     # eat early before vespers
            if rain:
                share = share * np.array([.85, .95, 1.1, 1.15])  # wait for the rain to ease
            share = rng.dirichlet(share / share.sum() * 300)
            for slot, s in zip(SLOTS[meal], share):
                slots.append({"date": d, "meal": meal, "slot": slot, "arrivals": int(round(served * s))})
    log, slot_counts = pd.DataFrame(rows), pd.DataFrame(slots)

    # Kitchen's current method: last week's turnout for this meal x this week's students + 10 %
    log["_rate"] = log["plates_served"] / log["plan_students"]
    last_week = log.groupby(["meal", log["date"].dt.day_of_week])["_rate"].shift(1).fillna(0.7)
    log["plates_prepared"] = (last_week * log["plan_students"] * 1.10).round(-1).astype(int)
    log["leftover_plates"] = (log["plates_prepared"] - log["plates_served"]).clip(lower=0)
    log["sold_out"] = (log["plates_served"] > log["plates_prepared"]).astype(int)
    return log.drop(columns="_rate"), slot_counts


def make_messy(log, seed=SEED):
    # Real spreadsheets are messy: give the cleaning step real work to do
    rng = np.random.default_rng(seed + 1)
    df = pd.concat([log, log.sample(frac=0.015, random_state=seed)], ignore_index=True)
    df["_order"] = df["date"]
    df = df.astype({"meal": object, "is_raining": object, "date": object})
    n = len(df)
    pick = lambda frac: rng.random(n) < frac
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
    df.loc[pick(0.005), "temperature_c"] = 999.0              # faulty thermometer
    df["plan_students"] = df["plan_students"].astype(float)
    df.loc[pick(0.01), "plan_students"] = np.nan
    df["plates_served"] = df["plates_served"].astype(float)
    df.loc[pick(0.008), "plates_served"] = np.nan             # count never written down
    m = pick(0.003)
    df.loc[m, "plates_served"] = -df.loc[m, "plates_served"]  # typo
    m = pick(0.002)
    df.loc[m, "plates_served"] = df.loc[m, "plates_served"] * 10  # extra zero
    return df.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)

print("Simulation functions ready (prior assumptions loaded)")
""")

# --------------------------- 1.3 the real student survey ----------------------
_survey_path = Path(__file__).resolve().parent.parent / "data" / "survey" / "survey_responses.csv"
_survey_csv = pd.read_csv(_survey_path).drop(columns=["Timestamp"]).to_csv(index=False)

md(r"""
### 1.3 What 46 Babcock students told us *(real data)*
We ran a 2-minute anonymous Google Form. Each question measures one number the model needs. The 46 answers are
included below (no names, emails or timestamps), so the notebook stays self-contained.
""")
code("SURVEY_CSV = r'''\n" + _survey_csv + "'''\n" + r"""
import io
survey_raw = pd.read_csv(io.StringIO(SURVEY_CSV))
DAYS_MAP = {"Never": 0.0, "1-2 days": 1.5, "3-4 days": 3.5, "5-6 days": 5.5, "Every day": 7.0}
SLOT_INDEX = {"First 30 min": 0, "Second 30 min": 1, "Third 30 min": 2, "Last 30 min": 3}
DISH_TYPES = {"Rice": "rice", "Beans": "beans", "Swallow": "swallow", "Yam": "yam",
              "Spaghetti": "spaghetti", "Akara": "akara", "Cornflakes": "cornflakes"}

def short_names(raw):
    # Give the long Google Form question titles short column names
    out = pd.DataFrame(index=raw.index)
    for col in raw.columns:
        c = col.lower()
        if c.startswith("which meal plan"):
            out["plan"] = raw[col].astype(str).str.strip()
        elif "special" in c and "diet" in c:
            out["special"] = raw[col]
        elif "how many days" in c:
            out["days_" + c.split("[")[1].split("]")[0].strip()] = raw[col].map(DAYS_MAP)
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
            key = next((v for k, v in DISH_TYPES.items() if col.split("[")[1].startswith(k)), None)
            if key:
                out["dish_" + key] = raw[col]
    return out

survey = short_names(survey_raw)
print(len(survey), "responses")
survey["plan"].value_counts()
""")
code(r"""
# Days per week each meal is eaten at the cafeteria, by meal plan (out of 7)
on_plan = survey[survey["plan"].isin(["3 meals a day", "2 meals a day"])]
days = on_plan.groupby("plan")[["days_breakfast", "days_lunch", "days_supper"]].mean().round(2)
days["n"] = on_plan["plan"].value_counts()
days
""")
code(r"""
weekend = pd.DataFrame({day: {m: on_plan[day].dropna().astype(str).str.contains(m.capitalize()).mean()
                              for m in MEALS} for day in ["saturday", "sunday"]}).round(2)
weekday_share = (on_plan[[f"days_{m}" for m in MEALS]].mean() / 7).round(2)
weekend["whole week (avg per day)"] = weekday_share.to_numpy()
print("Share of students who eat each meal at the cafeteria:")
display(weekend)
print("Exam weeks:", on_plan["exam"].value_counts().to_dict())
print("Rain - how likely to skip (1-5): mean", round(on_plan["rain"].mean(), 2), "| n =", on_plan["rain"].notna().sum())

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
d = on_plan[[f"days_{m}" for m in MEALS]].mean()
axes[0].bar(MEALS, d.values, color=[BLUE, ORANGE, AQUA], width=0.6)
axes[0].set_ylim(0, 7); axes[0].set_title("Days a week students eat each meal (of 7)"); axes[0].grid(axis="x", visible=False)
scores = {}
for key in DISH_TYPES.values():
    answered = on_plan[f"dish_{key}"].dropna().astype(str)
    eats = answered[answered != "Don't eat it"]
    scores[key] = pd.to_numeric(eats.str[0], errors="coerce").mean() * len(eats) / max(len(answered), 1)
scores = pd.Series(scores).sort_values()
axes[1].barh(scores.index, scores.values, color=BLUE, height=0.6); axes[1].grid(axis="y", visible=False)
axes[1].set_title("Dish appeal (average rating x share who eat it)")
plt.tight_layout(); plt.show()
""")
md(r"""
### 1.4 From survey answers to model assumptions
Each survey estimate is **blended with our prior guess**, which counts as 10 answers. With 46 answers the survey
dominates, but one odd answer cannot swing a number on its own. This matters most where few people answered (for example,
breakfast arrival times). Two conversions needed an assumption, written out in the code: "more/less often in exams" = about
25 % more/fewer meals, and "very likely to skip when it rains" (5) = skipping about half of rainy-day meals.
""")
code(r"""
PRIOR_WEIGHT = 10
blend = lambda est, n, prior: (est * n + prior * PRIOR_WEIGHT) / (n + PRIOR_WEIGHT)
prior = {"share3": SHARE_3MEAL[2024], "r3": dict(R3), "r2": dict(R2), "day": dict(DAY_EFFECT),
         "rain": float(np.mean(list(RAIN_EFFECT.values()))), "slots": {k: list(v) for k, v in SLOT_SHARE.items()},
         "appeal": dict(APPEAL)}
n, three = len(on_plan), on_plan["plan"] == "3 meals a day"
share3 = blend(three.mean(), n, prior["share3"])

new_r3, new_r2, new_day = {}, {}, dict(DAY_EFFECT)
for m in MEALS:
    weekly = on_plan[f"days_{m}"].mean() / 7
    sat, sun = weekend.loc[m, "saturday"], weekend.loc[m, "sunday"]
    weekday = max((7 * weekly - sat - sun) / 5, 0.02)    # weekly = (5 x weekday + sat + sun) / 7
    for dow, value, col in ((5, sat, "saturday"), (6, sun, "sunday")):
        new_day[(m, dow)] = blend(float(np.clip(value / weekday, 0.3, 1.7)), on_plan[col].notna().sum(),
                                  prior["day"].get((m, dow), 1.0))
    scale = 7 / (5 + new_day[(m, 5)] + new_day[(m, 6)])
    for target, mask, key in ((new_r3, three, "r3"), (new_r2, ~three, "r2")):
        g = on_plan.loc[mask, f"days_{m}"].dropna()
        est = g.mean() / 7 * scale if len(g) else prior[key][m]
        target[m] = float(np.clip(blend(est, len(g), prior[key][m]), 0.02, 0.98))

exam = on_plan["exam"].dropna()
exam_effect = blend(1 + 0.25 * ((exam == "More often").mean() - (exam == "Less often").mean()), len(exam), 1.0)
rain = on_plan["rain"].dropna()
rain_effect = blend(1 - 0.5 * ((rain - 1) / 4).mean(), len(rain), prior["rain"])

new_slots = {}
for m in MEALS:
    idx = on_plan[f"arrive_{m}"].map(SLOT_INDEX).dropna().astype(int)
    counts, p = np.bincount(idx, minlength=4).astype(float), np.array(prior["slots"][m])
    new_slots[m] = list((counts + PRIOR_WEIGHT * p / p.sum()) / (counts.sum() + PRIOR_WEIGHT))

dish_appeal = (scores / scores.mean()) ** 0.5
CATEGORY_DISHES = {"rice": ["rice"], "sabbath rice special": ["rice"], "beans": ["beans"], "swallow": ["swallow"],
                   "cereal & bread": ["cornflakes"], "yam & akara": ["yam", "akara"], "akara & pap": ["akara"],
                   "rice & pasta": ["rice", "spaghetti"], "moi-moi & plantain": ["akara"],
                   "pasta & swallow": ["spaghetti", "swallow"], "eko & yam": ["akara", "yam"],
                   "pasta & yam": ["spaghetti", "yam"]}
new_appeal = {cat: blend(float(np.clip(dish_appeal[ds].mean(), 0.85, 1.15)),
                         min(on_plan[f"dish_{d}"].notna().sum() for d in ds), prior["appeal"][cat])
              for cat, ds in CATEGORY_DISHES.items()}

# Replace the prior assumptions used by simulate()
SHARE_3MEAL = {k: share3 for k in SHARE_3MEAL}
R3, R2, DAY_EFFECT, SLOT_SHARE, APPEAL = new_r3, new_r2, new_day, new_slots, new_appeal
PHASE_EFFECT["exams"] = {m: exam_effect for m in MEALS}
RAIN_EFFECT = {m: rain_effect for m in MEALS}

pd.DataFrame({
    "prior guess": [prior["share3"], prior["r2"]["breakfast"], prior["r2"]["lunch"], prior["r2"]["supper"],
                    prior["day"].get(("lunch", 5), 1.0), prior["day"].get(("lunch", 6), 1.0), 1.03, prior["rain"]],
    "used (survey blended)": [share3, R2["breakfast"], R2["lunch"], R2["supper"], DAY_EFFECT[("lunch", 5)],
                              DAY_EFFECT[("lunch", 6)], exam_effect, rain_effect]},
    index=["share on 3-meal plan", "2-meal turnout: breakfast", "2-meal turnout: lunch", "2-meal turnout: supper",
           "Saturday lunch effect", "Sunday lunch effect", "exam-week effect (avg)", "rain effect"]).round(2)
""")
md(r"""
**What the survey changed** (these are real findings for the report)
- Almost everyone who answered is on the **2-meal plan**, far more than we guessed.
- Students on a plan **eat only about half of the lunches and suppers they have paid for**, and almost never breakfast.
  That is the main reason food goes to waste when the kitchen cooks for "everyone on the plan".
- **Weekend lunches are busier** than weekday lunches (no classes, and Saturday's special Sabbath meal).
- In **exam weeks most students eat at the cafeteria less**, the opposite of our guess.
- **Rain matters more than we thought**: the average "likely to skip" score is high.
- **Rice is the favourite**; yam and the take-away cornflakes breakfast are the least liked.

*Caveat:* 46 answers is a small sample, collected mostly through our own class networks, so it may not represent
every department or level. Percentages have a margin of error of roughly ±14 points. That is why every estimate is
blended with the prior.
""")
code(r"""
if USE_REAL_DATA:
    raw = pd.read_csv(REAL_DATA_PATH)
    slot_counts = pd.read_csv("data/slot_counts.csv", parse_dates=["date"])
else:
    true_log, slot_counts = simulate()          # now uses the survey-calibrated assumptions
    raw = make_messy(true_log)
    raw.to_csv("data/raw_meal_log.csv", index=False)
    slot_counts.to_csv("data/slot_counts.csv", index=False)
print("Raw meal log:", raw.shape, "| slot counts:", slot_counts.shape)
""")

# =============================================================================
md(r"""
## 2. Load and inspect the data *(Week 2, practical 1)*
We now pretend we have just received the kitchen's meal log as a CSV.
""")
code(r"""
raw = pd.read_csv("data/raw_meal_log.csv")
raw.head()
""")
code("raw.info()   # is_raining is text, plan_students has gaps")
code("raw.isna().sum()[lambda s: s > 0]   # missing values per column")
code("raw[['plates_served', 'temperature_c', 'plan_students']].describe()   # negative plates and 999 °C are impossible")
code("raw['meal'].value_counts()   # the same meal is written several ways")

# =============================================================================
md(r"""
## 3. Clean the data *(Week 3)*

| Problem | Fix | Why |
|---|---|---|
| `Lunch`, ` lunch`, `brkfst`, `dinner` | strip, lower-case, map aliases | one category per meal |
| two date formats | parse `YYYY-MM-DD` and `DD/MM/YYYY` **explicitly** | guessing can swap day and month |
| `Yes`/`No` mixed with 1/0 | map to 1/0 | models need numbers |
| duplicate rows | drop **after** fixing labels | `LUNCH` and `lunch` copies only match once cleaned |
| 999 °C | set to missing | recording error; filled later inside the pipeline |
| missing `plan_students` | fill from the same week | it is a weekly registry number, and the turnout target needs it |
| missing, negative or impossible `plates_served` | **drop the row** | never invent the target |
""")
code(r"""
def audit(df):
    served = pd.to_numeric(df["plates_served"], errors="coerce")
    temp = pd.to_numeric(df["temperature_c"], errors="coerce")
    return {"rows": len(df), "duplicate_rows": int(df.duplicated().sum()),
            "meal_spellings": int(df["meal"].nunique()),
            "missing_target": int(served.isna().sum()), "negative_target": int((served < 0).sum()),
            "impossible_temperature": int(((temp < 10) | (temp > 45)).sum())}


def tidy_text(s):
    out = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return out.astype(object).where(out.notna(), np.nan)


def clean(df_raw):
    df, log = df_raw.copy(), {"raw_rows": len(df_raw)}
    df["meal"] = tidy_text(df["meal"]).str.lower().replace({"brkfst": "breakfast", "dinner": "supper"})
    text = df["date"].astype("string").str.strip()
    df["date"] = pd.to_datetime(text.str[:10], format="%Y-%m-%d", errors="coerce").fillna(
                 pd.to_datetime(text, format="%d/%m/%Y", errors="coerce"))
    df["is_raining"] = pd.to_numeric(tidy_text(df["is_raining"]).str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}), errors="coerce").astype(float)
    for col in ["temperature_c", "plan_students", "plates_served"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[~df["temperature_c"].between(10, 45), "temperature_c"] = np.nan
    # plan_students is a WEEKLY registry figure, so a gap can be filled from the same week
    week = df["date"] - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")
    log["filled_plan_students"] = int(df["plan_students"].isna().sum())
    df["plan_students"] = df["plan_students"].fillna(df.groupby(week)["plan_students"].transform("median"))

    before = len(df); df = df.drop_duplicates()
    log["removed_duplicates"] = before - len(df)
    before = len(df); df = df.drop_duplicates(subset=["date", "meal"], keep="first")
    log["removed_same_meal_twice"] = before - len(df)
    bad_key = df["date"].isna() | ~df["meal"].isin(MEALS)
    log["removed_bad_date_or_meal"] = int(bad_key.sum()); df = df[~bad_key]
    bad_target = df["plates_served"].isna() | (df["plates_served"] < 0) | df["plan_students"].isna() | \
                 (df["plates_served"] > df["plan_students"])
    log["removed_bad_target"] = int(bad_target.sum()); df = df[~bad_target]
    df["plates_served"] = df["plates_served"].astype(int)
    log["clean_rows"] = len(df)
    return df.sort_values(["date", "meal"]).reset_index(drop=True), log


print("Audit:", audit(raw))
meals, cleaning_log = clean(raw)
print("Cleaning:", cleaning_log)
meals["meal"].value_counts()
""")
md(r"""
Missing **feature** values (temperature, rain, students on plan) are *not* dropped. They are filled inside the
model pipeline using statistics from the training data only, so no information leaks from the test period.
""")

# =============================================================================
md(r"""
## 4. Feature engineering *(Week 3)*

| Feature | Meaning | Known in advance? |
|---|---|---|
| `day_of_week`, `academic_phase`, `week_of_semester` | calendar | yes |
| `is_sabbath`, `friday_vespers`, `week_of_prayer`, `public_holiday` | Babcock / SDA calendar | yes |
| `meal_day` | weekday and meal combined, e.g. "Sat lunch" (lets a linear model treat Sabbath lunch differently from Sabbath breakfast) | yes |
| `turnout_rate` | plates served ÷ students on plan: **our learning target** | no |
| `rate_last_week` | turnout for the same meal on the same weekday last week | yes (for a one-week-ahead plan) |
| `rate_4wk_avg` | average turnout for the same meal and weekday over the previous 4 weeks | yes |
| `dish_category` | rice, beans, swallow, … from the menu | yes |

The lag features use `shift(1)` inside each (meal, weekday) group, so a row only ever sees **earlier** weeks.
Without the shift, the model would be shown the answer.
""")
code(r"""
def add_features(df):
    df = df.copy()
    dow = df["date"].dt.day_of_week
    df["day_of_week"] = df["date"].dt.day_name()
    df["academic_phase"] = df["date"].map(academic_phase)
    df["week_of_semester"] = df["date"].map(week_of_semester)
    df["is_sabbath"] = (dow == 5).astype(int)
    df["friday_vespers"] = ((dow == 4) & (df["meal"] == "supper")).astype(int)
    df["week_of_prayer"] = df["date"].map(is_week_of_prayer).astype(int)
    df["meal_day"] = df["day_of_week"].str[:3] + " " + df["meal"]      # e.g. "Sat lunch"
    df["dish_category"] = df["main_dish"].map(DISH_CATEGORY)
    df["turnout_rate"] = df["plates_served"] / df["plan_students"]
    df = df.sort_values(["date", "meal"]).reset_index(drop=True)
    past = df.groupby(["meal", "day_of_week"])["turnout_rate"]
    df["rate_last_week"] = past.shift(1)
    df["rate_4wk_avg"] = past.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    return df


df = add_features(meals)
df[["date", "meal_day", "academic_phase", "plan_students", "plates_served",
    "turnout_rate", "rate_last_week", "rate_4wk_avg"]].iloc[60:66].round(
    {"turnout_rate": 3, "rate_last_week": 3, "rate_4wk_avg": 3})
""")
code(r"""
# pivot table (Week 3): average turnout by weekday and meal during lectures
lectures = df[df["academic_phase"] == "lectures"]
(lectures.pivot_table(values="turnout_rate", index="day_of_week", columns="meal", aggfunc="mean")
         .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])[MEALS]
         .round(3))
""")

# =============================================================================
md("## 5. Exploratory analysis")
code(r"""
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
colors = {"breakfast": BLUE, "lunch": ORANGE, "supper": AQUA}

ax = axes[0, 0]
pivot = lectures.pivot_table(values="turnout_rate", index="day_of_week", columns="meal").reindex(days)
for meal in MEALS:
    ax.plot([d[:3] for d in days], pivot[meal] * 100, marker="o", color=colors[meal], label=meal)
ax.set_title("Turnout during lectures (% of students on a plan)"); ax.legend(ncol=3, loc="lower left")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))

ax = axes[0, 1]
order = ["orientation", "lectures", "exams", "mid_year_break", "long_vacation"]
phase = df.groupby("academic_phase")["plates_served"].mean().reindex(order)
ax.barh(phase.index, phase.values, color=BLUE, height=0.6); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_title("Average plates per meal by academic phase")
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

ax = axes[1, 0]
term = df[df["academic_phase"].isin(["lectures", "exams"])].dropna(subset=["is_raining"])
rain = term.groupby(["meal", "is_raining"])["turnout_rate"].mean().unstack().reindex(MEALS) * 100
x = np.arange(3)
ax.bar(x - 0.2, rain[0.0], 0.38, color=GREY, label="Dry day")
ax.bar(x + 0.2, rain[1.0], 0.38, color=BLUE, label="Rainy day")
ax.set_xticks(x, MEALS); ax.grid(axis="x", visible=False); ax.legend()
ax.set_title("Term time: rain keeps some students away")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))

ax = axes[1, 1]
daily = df.groupby("date")["plates_served"].sum()
ax.plot(daily.index, daily.values, color=BLUE, lw=0.8)
ax.axvspan(pd.Timestamp(TEST_START), daily.index.max(), color="#f0efec", zorder=0)
ax.text(pd.Timestamp(TEST_START), daily.max() * 0.98, "  test period", va="top", color="#52514e")
ax.set_title("Plates per day (dips = breaks)"); ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
plt.tight_layout(); plt.show()
""")
md(r"""
**What the charts show**
- Lunch has the highest turnout, and breakfast the lowest, mainly because most 2-meal students skip it.
- Saturday lunch (the Sabbath special) is the busiest meal of the week; Saturday and Sunday breakfasts are the quietest.
- Plate counts collapse in the breaks because most students leave. That is why we model the **rate** (turnout
  among students who are actually on campus on a plan), which stays comparable across term and breaks.
- Rain cuts turnout sharply, by roughly a third at every meal. That figure comes from the survey's "how likely are you to
  skip when it rains" answers.
""")

# =============================================================================
md(r"""
## 6. Features, target and leakage

- **Excluded because they are recorded after the meal (leakage):** `leftover_plates`, `sold_out`, `special_diet_served`.
- **Excluded on purpose:** `plates_prepared` is the kitchen's current decision; learning from it would just copy the old rule.
- **The fixed-menu trap.** The BUSA menu repeats every week, so "Monday lunch" *always* means "rice". The model cannot
  tell whether a meal is busy **because of the dish** or **because of the day**: the two are perfectly confounded.
  `day_of_week × meal` (and the lag features) already carry all the menu information. We test this in Section 9.4.
""")
code(r"""
NUMERIC = ["plan_students", "three_meal_share", "special_diet_students", "temperature_c",
           "week_of_semester", "rate_last_week", "rate_4wk_avg"]
BINARY = ["is_raining", "campus_event", "public_holiday", "is_sabbath", "friday_vespers", "week_of_prayer"]
CATEGORICAL = ["meal", "day_of_week", "academic_phase", "meal_day"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
TARGET = "plates_served"
assert not {"leftover_plates", "sold_out", "plates_prepared", TARGET} & set(FEATURES)
print(len(FEATURES), "features:", FEATURES)
""")

# =============================================================================
md(r"""
## 7. Time-based split *(why not `train_test_split`?)*
A random split would train on 14 March and test on 13 March, letting the model "see the future". For forecasting
we **train on the past and test on the future**: everything before 1 Feb 2025 is training data, and Feb–Jul 2025
is the untouched test set. Cross-validation uses `TimeSeriesSplit`, which always validates on a later period.
""")
code(r"""
train = df[df["date"] < TEST_START].reset_index(drop=True)
test = df[df["date"] >= TEST_START].reset_index(drop=True)
X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]
cv = TimeSeriesSplit(n_splits=4, test_size=len(train) // 8)   # folds cover the latest half of training
print(f"Train {train.date.min().date()} -> {train.date.max().date()}: {len(train):,} meals")
print(f"Test  {test.date.min().date()} -> {test.date.max().date()}: {len(test):,} meals")
for i, (tr, va) in enumerate(cv.split(X_train), 1):
    print(f"  fold {i}: train to {train.date[tr].max().date()}, validate "
          f"{train.date[va].min().date()} -> {train.date[va].max().date()}")
""")

# =============================================================================
md(r"""
## 8. Preprocessing pipeline and the turnout wrapper

- `ColumnTransformer`: median imputation + scaling for numbers, most-frequent imputation for flags,
  one-hot encoding (`handle_unknown="ignore"`) for categories. It sits inside a `Pipeline`, so it is
  learned from training folds only.
- `TurnoutRegressor` is a small class (Week 2 OOP) that trains any model on the **turnout rate** and returns
  **plates** = rate × students on plan. Because it returns plates, MAE is always reported in plates.
- Two baselines any model must beat: **seasonal naive** (same meal last week) and a **historical average**.
""")
code(r"""
def make_preprocessor(numeric, binary, categorical):
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ])


def pipe(model, categorical=CATEGORICAL):
    return Pipeline([("prep", make_preprocessor(NUMERIC, BINARY, categorical)), ("model", model)])


class TurnoutRegressor(BaseEstimator, RegressorMixin):
    # Learns the turnout RATE; predicts PLATES = rate x students on a meal plan
    def __init__(self, estimator=None, population="plan_students"):
        self.estimator = estimator
        self.population = population

    def fit(self, X, y):
        rate = np.asarray(y, float) / X[self.population].to_numpy(float)
        self.estimator_ = clone(self.estimator).fit(X, rate)
        return self

    def predict(self, X):
        return self.estimator_.predict(X) * X[self.population].to_numpy(float)


class SeasonalNaive(BaseEstimator, RegressorMixin):
    # Same meal, same weekday, last week's turnout x this week's students
    def fit(self, X, y):
        self.fallback_ = float(np.nanmean(np.asarray(y, float) / X["plan_students"].to_numpy(float)))
        return self

    def predict(self, X):
        return (X["rate_last_week"].fillna(self.fallback_) * X["plan_students"]).to_numpy(float)


class HistoricalAverage(BaseEstimator, RegressorMixin):
    # Average turnout for the same meal, weekday and phase in the training data
    def fit(self, X, y):
        data = X.assign(_rate=np.asarray(y, float) / X["plan_students"].to_numpy(float))
        self.table_ = data.groupby(["meal", "day_of_week", "academic_phase"])["_rate"].mean()
        self.fallback_ = data.groupby("meal")["_rate"].mean()
        return self

    def predict(self, X):
        keys = pd.MultiIndex.from_frame(X[["meal", "day_of_week", "academic_phase"]])
        rate = pd.Series(self.table_.reindex(keys).to_numpy(), index=X.index)
        rate = rate.fillna(X["meal"].map(self.fallback_))
        return (rate * X["plan_students"]).to_numpy(float)


def regression_scores(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),   # squared=False was removed in sklearn 1.6
            "R2": r2_score(y_true, y_pred),
            "WAPE %": 100 * np.abs(y_true - y_pred).sum() / y_true.sum(),
            "bias": float(np.mean(y_pred - y_true))}
""")

# =============================================================================
md(r"""
## 9. Layer 1: how many plates? *(regression)*

Every model is tuned with `GridSearchCV` on the training period using time-series folds. The **winner is chosen
by cross-validated MAE**; only then do we look at the test set, once. Test-set metrics:
**MAE** (plates), **RMSE**, **R²**, **WAPE** (error as % of plates, fair across meals) and **bias**
(positive = we over-forecast on average).
""")
code(r"""
rs = SEED
candidates = {
    "Seasonal naive (last week)": (SeasonalNaive(), None),
    "Historical average": (HistoricalAverage(), None),
    "Linear Regression": (TurnoutRegressor(pipe(LinearRegression())), None),
    "Ridge": (TurnoutRegressor(pipe(Ridge())), {"estimator__model__alpha": [0.1, 1, 10, 100]}),
    "Decision Tree": (TurnoutRegressor(pipe(DecisionTreeRegressor(random_state=rs))),
                      {"estimator__model__max_depth": [4, 8, 12, None],
                       "estimator__model__min_samples_leaf": [1, 5, 20]}),
    "Random Forest": (TurnoutRegressor(pipe(RandomForestRegressor(n_estimators=200, random_state=rs))),
                      {"estimator__model__max_depth": [None, 12], "estimator__model__min_samples_leaf": [1, 5]}),
    "Gradient Boosting": (TurnoutRegressor(pipe(HistGradientBoostingRegressor(random_state=rs))),
                          {"estimator__model__learning_rate": [0.05, 0.1],
                           "estimator__model__max_leaf_nodes": [15, 31],
                           "estimator__model__max_iter": [200, 400]}),
}

rows, fitted, searches = [], {}, {}
for name, (model, grid) in candidates.items():
    if grid:
        search = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        search.fit(X_train, y_train)
        best, cv_mae, params = search.best_estimator_, -search.best_score_, search.best_params_
        searches[name] = search
    else:
        cv_mae = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error").mean()
        best, params = clone(model).fit(X_train, y_train), {}
    fitted[name] = best
    test_scores = regression_scores(y_test, best.predict(X_test))
    rows.append({"model": name, "CV MAE": cv_mae, "train MAE": mean_absolute_error(y_train, best.predict(X_train)),
                 **{f"test {k}": v for k, v in test_scores.items()},
                 "best params": {k.split("__")[-1]: v for k, v in params.items()}})

results = pd.DataFrame(rows).sort_values("CV MAE").reset_index(drop=True)
best_name = results.loc[0, "model"]
best_model = fitted[best_name]
print("Chosen by cross-validation:", best_name)
results.round(2)
""")
code(r"""
fig, ax = plt.subplots(figsize=(8, 3.6))
r = results.sort_values("test MAE", ascending=False)
ax.barh(r["model"], r["test MAE"], color=[BLUE if m == best_name else GREY for m in r["model"]], height=0.6)
for y, v in enumerate(r["test MAE"]):
    ax.text(v + 1, y, f"{v:.0f}", va="center", color="#52514e")
ax.grid(axis="y", visible=False); ax.set_xlabel("Mean absolute error on the test period (plates per meal)")
ax.set_title("Lower is better"); plt.show()
""")
md(r"""
**How to read the comparison** *(exact numbers can differ slightly in Colab because of library versions)*
- **Every ML model beats both baselines, and the tree models by far:** gradient boosting's test error is about two-thirds
  lower than the historical average and roughly 70 % lower than "same as last week". The baselines are what a kitchen could
  do with a notebook and no ML.
- **Gradient boosting wins by cross-validation, with Random Forest close behind.** The survey revealed strong
  *interactions*: weekend lunches and Sunday suppers are much busier, rain cuts turnout by about a third, and exams
  lower it. Trees capture these combinations. Ridge and Linear Regression cannot, so their error is about twice as large.
  This matches the literature, where boosted trees usually win on canteen data.
- **Choose by CV, not by test score.** Random Forest happens to score slightly better on the test period, but gradient
  boosting won cross-validation. Picking by the test score would turn the test set into a validation set.
- **Overfitting check (Week 5):** the tree models have a training MAE below their test MAE. They memorise some noise, but
  their validation and test errors are still the lowest, so they generalise best.
- **R² is high for the good models (about 0.99) but not proof of a perfect model.** Plate counts swing from a few hundred in
  the breaks to thousands in term, which inflates R². As the Week 3 slides warn, **MAE** (plates) and **WAPE** (about 5 %
  of plates for the best model) are the honest measures.
- **Bias is positive:** the models slightly over-forecast the test period (cooking a bit too much rather than too
  little, the safer direction for students). We come back to this in Section 10.
""")
md(r"""
### 9.1 Forecast vs reality on the unseen test period
""")
code(r"""
test_pred = best_model.predict(X_test)
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, meal in zip(axes, MEALS):
    m = (test["meal"] == meal).to_numpy()
    ax.plot(test["date"][m], y_test[m], color=BLUE, lw=1.6, label="Actual plates")
    ax.plot(test["date"][m], test_pred[m], color=ORANGE, lw=1.6, label=f"Forecast ({best_name})")
    ax.plot(test["date"][m], test["plates_prepared"][m], color=AQUA, lw=1, label="Kitchen's current method")
    ax.set_title(meal.capitalize()); ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
axes[0].legend(ncol=3, loc="lower left"); plt.tight_layout(); plt.show()

def scores_by(column):
    return pd.DataFrame({g: regression_scores(y_test[test[column] == g], test_pred[(test[column] == g).to_numpy()])
                         for g in test[column].unique()}).T[["MAE", "WAPE %", "bias"]]

print("By meal:"); display(scores_by("meal").round(1))
print("By academic phase (test period has lectures, exams and the long vacation):")
scores_by("academic_phase").round(1)
""")
md(r"""
Reporting by meal and phase matters: a model can look fine on average and still fail on, say, Sabbath lunch or
the first week of a break. Errors in plates are largest at lunch (the biggest meal), but as a percentage (WAPE)
all three meals are similar.
""")
md(r"""
### 9.2 Residuals *(Week 3)*
""")
code(r"""
resid = y_test - test_pred
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.scatter(test_pred, resid, s=10, alpha=0.4, color=BLUE)
ax.axhline(0, color="#52514e", lw=1)
ax.set_xlabel("Forecast plates"); ax.set_ylabel("Actual − forecast")
ax.set_title("Residuals: no strong pattern means the model captured the structure"); plt.show()
""")
md(r"""
### 9.3 What drives the forecast? *(permutation importance)*
Shuffle one feature on the test set and see how much worse the MAE gets.
""")
code(r"""
imp = permutation_importance(best_model, X_test, y_test, scoring="neg_mean_absolute_error",
                             n_repeats=5, random_state=SEED, n_jobs=-1)
importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(importance.index, importance.clip(lower=0), color=BLUE, height=0.6)
ax.grid(axis="y", visible=False); ax.set_xlabel("Increase in MAE when shuffled (plates)")
ax.set_title("Feature importance"); plt.show()
""")
md(r"""
### 9.4 Does adding the menu help? (testing the fixed-menu trap)
We compare four feature sets with the winning model type, using cross-validated MAE on the training period.
""")
code(r"""
def same_model_with(categorical):
    base = clone(best_model)
    if isinstance(base, TurnoutRegressor):
        inner = base.estimator.named_steps["model"]
        return TurnoutRegressor(Pipeline([("prep", make_preprocessor(NUMERIC, BINARY, categorical)),
                                          ("model", clone(inner))]))
    return base

base_cats = ["meal", "day_of_week", "academic_phase"]
variants = {"weekday + meal only": base_cats,
            "+ dish_category": base_cats + ["dish_category"],
            "+ meal_day (our model)": base_cats + ["meal_day"],
            "+ meal_day + dish_category": base_cats + ["meal_day", "dish_category"]}
ablation = {}
for label, cats in variants.items():
    ablation[label] = -cross_val_score(same_model_with(cats), train[NUMERIC + BINARY + cats], y_train,
                                       cv=cv, scoring="neg_mean_absolute_error").mean()
pd.Series(ablation, name="CV MAE (plates)").round(2)
""")
md(r"""
**What this shows**
- With only separate weekday and meal columns, it is hard for a model to learn that "Saturday *lunch* is special" (a linear
  model cannot learn it at all). Adding `dish_category` helps, but only because each dish stands in for a
  weekday-meal combination: `dish_category` alone does about as well as `meal_day` alone.
- Adding the dish *on top of* `meal_day` changes the error by only about 2 plates (under 2 %). The dish is completely
  determined by the weekday and meal, so it carries **no new information**; at most it groups similar meals (e.g. all
  rice days) into one handy split for the trees. This is the fixed-menu trap: **with a menu that never changes, meal
  counts cannot tell us which dishes students prefer**. That is why the survey asked students to rate the dishes,
  and why we used those ratings to set how strongly each dish draws students.
- This is also a lesson in **confounding**: "rice days are busy" and "Mondays are busy" are the same statement in this data.
""")

# =============================================================================
md(r"""
## 10. How much to cook? *(newsvendor rule)*

A forecast is the *expected* number of plates. If the kitchen cooks exactly that, it runs short at about half
of all meals. The best quantity depends on what each mistake costs:

$$\tau = \frac{\text{shortage cost}}{\text{shortage cost} + \text{waste cost}}$$

With ₦1,000 per student unserved and ₦700 per wasted plate, τ ≈ 0.59: cook the amount that covers demand at
about 59 % of meals. We compare two ways to get that quantile:

1. **Forecast + buffer:** take the winning model's forecast and multiply it by the τ-quantile of
   *actual ÷ forecast* measured on the cross-validation folds, i.e. how wrong the model was on weeks it had not seen.
2. **Gradient-boosting quantile model:** `HistGradientBoostingRegressor(loss="quantile")` learns the quantile directly.
""")
code(r"""
TAU = SHORTAGE_COST / (SHORTAGE_COST + WASTE_COST)
gb_params = {k.split("__")[-1]: v for k, v in searches["Gradient Boosting"].best_params_.items()}

def quantile_model(q):
    return TurnoutRegressor(pipe(HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                                               random_state=SEED, **gb_params)))

def plan_costs(actual, cooked):
    actual, cooked = np.asarray(actual, float), np.asarray(cooked, float)
    waste, short = np.clip(cooked - actual, 0, None), np.clip(actual - cooked, 0, None)
    return {"plates wasted": int(waste.sum()), "plates short": int(short.sum()),
            "meals with a shortage %": round(100 * (short > 0).mean(), 1),
            "cost (naira)": int(waste.sum() * WASTE_COST + short.sum() * SHORTAGE_COST)}

def out_of_fold_ratios(model, X, y, cv):
    # actual / forecast on each validation fold = how wrong the model is on weeks it has not seen
    ratios = []
    for tr, va in cv.split(X):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        ratios.append(y.iloc[va].to_numpy(float) / np.clip(m.predict(X.iloc[va]), 1, None))
    return np.concatenate(ratios)

ratios = out_of_fold_ratios(best_model, X_train, y_train, cv)   # training period only: no test leakage

def evaluated(plan, q, cook):
    return {"plan": plan, **plan_costs(y_test, cook), "coverage %": round(100 * np.mean(y_test <= cook), 1),
            "pinball loss": round(mean_pinball_loss(y_test, cook, alpha=q), 1)}

rows = [{"plan": "Kitchen's current method (last week + 10 %)", **plan_costs(y_test, test["plates_prepared"])},
        {"plan": f"Cook the forecast ({best_name})", **plan_costs(y_test, test_pred)}]
for q in [0.5, round(TAU, 2), 0.7, 0.8, 0.9]:
    rows.append(evaluated(f"Forecast + buffer, tau = {q}", q, np.ceil(test_pred * np.quantile(ratios, q))))
for q in [round(TAU, 2), 0.8]:
    cook = np.ceil(quantile_model(q).fit(X_train, y_train).predict(X_test))
    rows.append(evaluated(f"GB quantile model, tau = {q}", q, cook))
cook_table = pd.DataFrame(rows)
print(f"tau = {TAU:.2f}")
cook_table
""")
code(r"""
q_rows = cook_table[cook_table["plan"].str.startswith("Forecast + buffer")]
cur = cook_table.iloc[0]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(q_rows["plates wasted"], q_rows["plates short"], marker="o", color=ORANGE, label="Forecast + buffer")
for _, r in q_rows.iterrows():
    ax.annotate(r["plan"].split("= ")[1], (r["plates wasted"], r["plates short"]), xytext=(6, 4),
                textcoords="offset points", color="#52514e", fontsize=9)
ax.scatter([cur["plates wasted"]], [cur["plates short"]], s=70, color=AQUA, zorder=3, label="Current method")
ax.set_xlim(0, None); ax.set_ylim(0, None)
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}")); ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax.set_xlabel("Plates cooked but not eaten (test period)"); ax.set_ylabel("Plates short")
ax.set_title("Waste vs shortage: tau chooses the trade-off"); ax.legend(); plt.show()
""")
md(r"""
**Reading the table**
- **The current rule is bad at both:** "last week + 10 %" both over-cooks and runs short, because it reacts to rain,
  weekends and exams a week late. Every model-based plan beats it on waste *and* shortages at every τ, and costs about
  50–78 % less.
- **Moving τ trades waste for shortages,** just as moving a classification threshold trades precision for recall (Week 4).
- **Coverage should be close to τ** (a 0.8 plan should fully serve about 80 % of meals). Here the *forecast + buffer*
  plans cover **more** than τ, because the forecast already over-forecasts this period (Section 9) and the buffer is
  added on top. For the same reason, the cheapest plan in this test is simply cooking the forecast, not exactly τ = 0.59.
- **No method stays calibrated forever.** In our app, trained on data up to last week, both methods covered *fewer* meals
  than τ on the most recent weeks. So the app re-learns its buffer from errors across all the data (including the latest
  weeks) before using it. With real data, **check coverage every month and adjust τ**; the newsvendor rule is only
  optimal when the plan is calibrated.
- The costs are assumptions; management chooses τ after confirming them with Catering.
""")

# =============================================================================
md(r"""
## 11. Layer 2: special diet vs main menu
Special-diet students are a fixed list approved by the University Dietician, so a simple model is enough:
the average special-diet turnout for each meal and phase × the number of students on the list.
""")
code(r"""
sd_rate = (train["special_diet_served"] / train["special_diet_students"]).groupby(
           [train["meal"], train["academic_phase"]]).mean()
keys = pd.MultiIndex.from_frame(test[["meal", "academic_phase"]])
sd_pred = sd_rate.reindex(keys).to_numpy() * test["special_diet_students"].to_numpy()
main_pred = test_pred - sd_pred
print(f"Special diet: MAE {mean_absolute_error(test['special_diet_served'], sd_pred):.1f} plates "
      f"(average {test['special_diet_served'].mean():.0f} per meal)")
pd.DataFrame({"date": test["date"].dt.date, "meal": test["meal"], "forecast total": test_pred.round(),
              "special diet": sd_pred.round(), "main menu": main_pred.round()}).head(6)
""")

# =============================================================================
md(r"""
## 12. Layer 3: how many serving lines? *(classification)*

To roster serving staff, the kitchen needs to know how busy each **30-minute slot** will be:

| Level | Students arriving in 30 minutes | Serving lines to open (assumption) |
|---|---|---|
| Low | under 900 | 2 |
| Medium | 900 – 1,799 | 4 |
| High | 1,800 or more | 6 (all lines, or queues build up) |

We compare the four classifiers from Weeks 4–5 with **macro F1** (each level counts equally).
""")
code(r"""
day_cols = ["date", "meal", "day_of_week", "meal_day", "academic_phase", "plan_students", "temperature_c",
            "is_raining", "campus_event", "public_holiday", "is_sabbath", "friday_vespers", "week_of_prayer"]
crowd = slot_counts.copy()
crowd["date"] = pd.to_datetime(crowd["date"])
crowd = crowd.merge(df[day_cols], on=["date", "meal"], how="inner").sort_values(["date", "meal", "slot"])
crowd["slot_rate"] = crowd["arrivals"] / crowd["plan_students"]
crowd["slot_rate_last_week"] = crowd.groupby(["meal", "day_of_week", "slot"])["slot_rate"].shift(1)
crowd["busy_level"] = np.select([crowd["arrivals"] >= 1800, crowd["arrivals"] >= 900],
                                ["High", "Medium"], default="Low")
crowd = crowd.reset_index(drop=True)
LEVELS = ["Low", "Medium", "High"]

C_NUM = ["plan_students", "temperature_c", "slot_rate_last_week"]
C_BIN = ["is_raining", "campus_event", "public_holiday", "is_sabbath", "friday_vespers", "week_of_prayer"]
C_CAT = ["meal", "slot", "day_of_week", "meal_day", "academic_phase"]
C_FEATURES = C_NUM + C_BIN + C_CAT

c_train = crowd[crowd["date"] < TEST_START].reset_index(drop=True)
c_test = crowd[crowd["date"] >= TEST_START].reset_index(drop=True)
Xc_train, yc_train = c_train[C_FEATURES], c_train["busy_level"]
Xc_test, yc_test = c_test[C_FEATURES], c_test["busy_level"]
c_cv = TimeSeriesSplit(n_splits=4, test_size=len(c_train) // 8)
print(crowd["busy_level"].value_counts(normalize=True).reindex(LEVELS).round(3).to_dict(),
      "|", len(c_train), "train slots,", len(c_test), "test slots")
""")
code(r"""
def cpipe(model):
    return Pipeline([("prep", make_preprocessor(C_NUM, C_BIN, C_CAT)), ("model", model)])

classifiers = {
    "Logistic Regression": (cpipe(LogisticRegression(max_iter=2000)), {"model__C": [0.1, 1, 10]}),
    "KNN": (cpipe(KNeighborsClassifier()), {"model__n_neighbors": list(range(1, 16))}),
    "Decision Tree": (cpipe(DecisionTreeClassifier(random_state=SEED)), {"model__max_depth": [2, 3, 5, 8, None]}),
    "SVM": (cpipe(SVC(random_state=SEED)), {"model__C": [0.1, 1, 10], "model__kernel": ["linear", "rbf"]}),
}
c_rows, c_fitted, c_search = [], {}, {}
for name, (model, grid) in classifiers.items():
    s = GridSearchCV(model, grid, cv=c_cv, scoring="f1_macro", n_jobs=-1, return_train_score=True)
    s.fit(Xc_train, yc_train)
    c_fitted[name], c_search[name] = s.best_estimator_, s
    pred = s.best_estimator_.predict(Xc_test)
    c_rows.append({"model": name, "CV macro F1": s.best_score_,
                   "train macro F1": s.cv_results_["mean_train_score"][s.best_index_],
                   "test macro F1": f1_score(yc_test, pred, average="macro"),
                   "best params": {k.split("__")[-1]: v for k, v in s.best_params_.items()}})
c_results = pd.DataFrame(c_rows).sort_values("CV macro F1", ascending=False).reset_index(drop=True)
best_clf_name = c_results.loc[0, "model"]
best_clf = c_fitted[best_clf_name]
print("Chosen by cross-validation:", best_clf_name)
c_results.round(3)
""")
code(r"""
# Tuning curves (Week 4-5 labs): KNN k and tree depth, training vs validation F1
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, (name, param, label) in zip(axes, [("KNN", "param_model__n_neighbors", "k"),
                                           ("Decision Tree", "param_model__max_depth", "max_depth")]):
    res = pd.DataFrame(c_search[name].cv_results_)
    x = [str(v) for v in res[param]]
    ax.plot(x, res["mean_test_score"], marker="o", color=BLUE, label="validation")
    ax.plot(x, res["mean_train_score"], marker="o", color=ORANGE, label="training")
    ax.set_xlabel(label); ax.set_ylabel("macro F1"); ax.set_title(name); ax.legend()
plt.tight_layout(); plt.show()
""")
md(r"""
**k = 1** and an **unlimited-depth tree** score a perfect 1.0 on the training folds but clearly less on validation:
that is overfitting, because they memorise the training slots. Larger k and shallower trees close the gap. Note that
the unlimited tree still has the best *validation* score of the tree settings: some overfitting is acceptable if the model
still generalises best, and the gap tells us how much to trust it. Busy levels are imbalanced (most slots are Low, few are
High), which is why we use **macro F1** rather than accuracy.
""")
code(r"""
c_pred = best_clf.predict(Xc_test)
print(pd.DataFrame(confusion_matrix(yc_test, c_pred, labels=LEVELS),
                   index=[f"actual {l}" for l in LEVELS], columns=[f"pred {l}" for l in LEVELS]), "\n")
print(classification_report(yc_test, c_pred, labels=LEVELS, digits=3))
""")
md(r"""
**Mistakes in kitchen terms** *(Week 4: false positives vs false negatives)*
- **False negative for High** (we said Low/Medium, it was High): too few serving lines are open, queues build up and
  students give up on the meal. This is the costly mistake, so **recall on High** matters most.
- **False positive for High** (we said High, it was not): extra staff stand at a quiet line. It costs wages but harms no one.
""")
code(r"""
# The staffing plan for one day in the test period: busy level and serving lines per slot
LINES = {"Low": 2, "Medium": 4, "High": 6}
day = c_test[(c_test["academic_phase"] == "lectures") & (c_test["is_sabbath"] == 1)]["date"].iloc[0]
view = c_test[c_test["date"] == day].assign(predicted=lambda d: best_clf.predict(d[C_FEATURES]))
rank = {"Low": 0, "Medium": 1, "High": 2}
if hasattr(best_clf, "predict_proba"):      # expected busyness breaks ties between equal levels
    proba = pd.DataFrame(best_clf.predict_proba(view[C_FEATURES]), columns=best_clf.classes_, index=view.index)
    view["busy_score"] = proba.get("Medium", 0) + 2 * proba.get("High", 0)
else:
    view["busy_score"] = view["predicted"].map(rank)
print("Staffing plan for", day.strftime("%A %d %B %Y"))
for meal in MEALS:
    v = view[view["meal"] == meal]
    peak = v.loc[v["busy_score"].idxmax(), "slot"]
    print(f"  {meal:9s} " + "  ".join(f"{s} {LINES[p]} lines" for s, p in zip(v["slot"], v["predicted"]))
          + f"  | busiest: {peak}")
view.assign(lines=view["predicted"].map(LINES))[["meal", "slot", "predicted", "lines", "busy_level", "arrivals"]] \
    .rename(columns={"busy_level": "actual level"})
""")
md(r"""
The table puts the prediction next to what actually happened. Over the whole test period about 95 % of slots are
predicted correctly, but not all, so the supervisor should still move staff between lines when a queue builds up unexpectedly.
""")

# =============================================================================
md(r"""
## 13. Save the models *(Week 4: save preprocessing and model together)*
Each saved file contains the whole pipeline (imputation, scaling, encoding and model). In Colab, download them
from the Files panel on the left. **Note:** the plates model uses our own `TurnoutRegressor` class, so any
program that loads it must define or import that same class first. (The project's app uses the identical class
from `src/models.py`.)
""")
code(r"""
import joblib
Path("models").mkdir(exist_ok=True)
joblib.dump(best_model, "models/plates_forecaster.joblib")
joblib.dump({round(q, 2): float(np.quantile(ratios, q)) for q in np.arange(0.05, 0.951, 0.05)},
            "models/cook_buffer_ratios.joblib")          # the forecast + buffer method
joblib.dump(best_clf, "models/staffing_classifier.joblib")
reloaded = joblib.load("models/plates_forecaster.joblib")
print("Reload check:", round(float(reloaded.predict(X_test.head(1))[0])), "plates forecast vs",
      int(y_test.iloc[0]), "actual")
""")

# =============================================================================
md(r"""
## 14. Limitations, responsible use and next steps

**Limitations**
1. **Simulated data.** The patterns follow Babcock's menu, timetable and meal plans, but the numbers are
   assumptions. Real accuracy is unknown until we train on real cafeteria counts.
2. **Fixed menu.** With a rotation that never changes, the model cannot learn dish preferences (Section 9.4).
3. **Censored demand.** If a dish runs out, the count shows plates *available*, not plates *wanted*. Real data
   must record when food ran out.
4. **Lag features need fresh data.** The one-week-ahead forecast relies on last week's counts being recorded.
5. **Inputs must be right.** A wrong weather forecast or a missed campus event gives a wrong forecast.

**Responsible use.** Only aggregate counts are used, never individual students' eating habits. The forecast
supports, and does not replace, the catering manager's judgement.

**Next steps.** (1) Get real meal counts and plan numbers from Catering & Food Services, or start counting;
(2) run a short student survey to calibrate the assumptions; (3) collect timestamped counts for the busy-level model;
(4) retrain every month as real data arrives.
""")
md(r"""
## 15. Defence preparation: likely questions
- **Why predict the turnout rate instead of plates?** Students prepay and cannot cook, so demand = students on
  a plan × turnout. The rate is stable across term and breaks; raw counts are not.
- **Why not a random train/test split?** It leaks the future into training. Forecasts must be tested on later dates.
- **Why are lag features allowed?** Last week's count is known when we plan next week. `shift(1)` guarantees no row sees its own answer.
- **Why choose by CV score, not test score?** Choosing by test score turns the test set into a validation set.
- **Why not just cook the forecast?** The best quantity is not the average; it depends on the cost of waste versus
  shortage (newsvendor rule: cook the τ-quantile).
- **Why the forecast + buffer instead of a quantile model?** It builds on the best plates model, and its buffer comes
  from that model's own errors on unseen weeks. Both methods drift out of calibration at times, so coverage is checked monthly.
- **Why macro F1 for busy levels?** Each level counts equally, so the model cannot look good by ignoring the rarer High slots.
- **Why does adding the menu not help?** The menu repeats weekly, so it carries no information beyond weekday × meal.
- **Why did gradient boosting win?** The survey showed strong interactions (weekend × meal, rain, exams). Trees capture
  combinations like these; linear models cannot, so Ridge's error is about twice as large.
- **Random Forest scored better on the test set, so why not choose it?** We choose by cross-validation. Choosing by test
  score would make the test result dishonest.
- **How can 46 survey answers train a model?** The survey does not give meal counts. It measures the behaviour that produces
  them (turnout per meal, weekend, exam and rain effects, arrival times, dish preferences). Those numbers drive the simulated
  meal log the models learn from, and each one is blended with a prior because 46 is a small sample.
- **R² is 0.99, so is the model nearly perfect?** No. Term-versus-break swings inflate R²; MAE and WAPE are the honest measures.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(cells)} cells -> {OUT}")
