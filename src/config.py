"""
Project configuration: paths, Babcock cafeteria facts, business assumptions and model features.

Week 4 habit: settings live in ONE place. When the group gets real records, the numbers to
check first are the assumptions in src/simulate.py and the costs below.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_LOG_PATH = DATA_DIR / "raw" / "meal_log_raw.csv"          # messy kitchen log (simulated)
SLOT_PATH = DATA_DIR / "raw" / "slot_counts.csv"              # arrivals per 30-min slot
WEATHER_PATH = DATA_DIR / "external" / "weather_ilishan_remo.csv"   # REAL weather (Open-Meteo)
CLEAN_PATH = DATA_DIR / "processed" / "meal_log_clean.csv"
SLOT_TABLE_PATH = DATA_DIR / "processed" / "slot_table.csv"
REAL_LOG_PATH = DATA_DIR / "real" / "meal_log_real.csv"       # uploaded real records
REAL_SLOT_PATH = DATA_DIR / "real" / "slot_counts_real.csv"
SURVEY_PATH = DATA_DIR / "survey" / "survey_responses.csv"          # REAL student survey answers
CALIBRATION_PATH = DATA_DIR / "survey" / "calibration.json"         # survey -> simulation assumptions
MIN_REAL_WEEKS = 8              # retraining on real data needs at least this much history
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PLATES_MODEL_PATH = MODELS_DIR / "plates_forecaster.joblib"
QUANTILE_MODELS_PATH = MODELS_DIR / "cook_quantity_models.joblib"
STAFFING_MODEL_PATH = MODELS_DIR / "staffing_classifier.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

# ---------------------------------------------------------------------------
# Data window, validation and reproducibility
# ---------------------------------------------------------------------------
SEED = 42
DATA_START = "2022-09-05"       # first Monday of the 2022/23 session; history runs to yesterday
TEST_WEEKS = 26                 # the most recent 26 weeks are the untouched test period
CV_SPLITS = 4                   # TimeSeriesSplit folds over the latest half of the training data

# ---------------------------------------------------------------------------
# Babcock University cafeteria (Ilishan-Remo, Ogun State)
# ---------------------------------------------------------------------------
LATITUDE, LONGITUDE = 6.894, 3.718
RAIN_THRESHOLD_MM = 5.0         # a "rainy day" = 5 mm or more (about 1 day in 4 here)

MEALS = ["breakfast", "lunch", "supper"]
MEAL_TIMES = {"breakfast": "8:00–10:00", "lunch": "12:00–14:00", "supper": "17:00–19:00"}
SLOTS = {"breakfast": ["08:00", "08:30", "09:00", "09:30"],
         "lunch": ["12:00", "12:30", "13:00", "13:30"],
         "supper": ["17:00", "17:30", "18:00", "18:30"]}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PHASES = ["orientation", "lectures", "exams", "mid_year_break", "long_vacation"]
PHASE_LABELS = {"orientation": "Orientation week", "lectures": "Lectures", "exams": "Exams",
                "mid_year_break": "Mid-year break", "long_vacation": "Long vacation"}

# The real BUSA weekly meal plan: weekday (0 = Monday) -> (main menu, special diet, dish category)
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

# ---------------------------------------------------------------------------
# Business assumptions (confirm with Catering & Food Services)
# ---------------------------------------------------------------------------
WASTE_COST = 700                # naira of ingredients lost per plate cooked but not eaten
SHORTAGE_COST = 1000            # naira cost per student left unserved
QUANTILES = [0.1, 0.5, 0.6, 0.7, 0.8, 0.9]   # cook-quantity models trained for these levels
SPECIAL_DIET_BUFFER = 1.10      # cook 10 % extra special-diet plates (small, known group)

# Serving-line staffing from the busy level of a 30-minute slot
LEVELS = ["Low", "Medium", "High"]
HIGH_ARRIVALS = 1800            # students arriving in 30 minutes -> long queues without extra lines
MEDIUM_ARRIVALS = 900
SERVING_LINES = {"Low": 2, "Medium": 4, "High": 6}

# ---------------------------------------------------------------------------
# Model features (all known before the meal)
# ---------------------------------------------------------------------------
TARGET = "plates_served"
NUMERIC = ["plan_students", "three_meal_share", "special_diet_students", "temperature_c",
           "week_of_semester", "rate_last_week", "rate_4wk_avg"]
BINARY = ["is_raining", "campus_event", "public_holiday", "is_sabbath", "friday_vespers", "week_of_prayer"]
CATEGORICAL = ["meal", "day_of_week", "academic_phase", "meal_day"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
LEAKAGE = ["leftover_plates", "sold_out", "special_diet_served", "plates_prepared"]

SLOT_NUMERIC = ["plan_students", "temperature_c", "slot_rate_last_week"]
SLOT_BINARY = ["is_raining", "campus_event", "public_holiday", "is_sabbath", "friday_vespers", "week_of_prayer"]
SLOT_CATEGORICAL = ["meal", "slot", "day_of_week", "meal_day", "academic_phase"]
SLOT_FEATURES = SLOT_NUMERIC + SLOT_BINARY + SLOT_CATEGORICAL
