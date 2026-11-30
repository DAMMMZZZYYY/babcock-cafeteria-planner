"""
Audit, clean and engineer features (Weeks 2-3). The same steps run on the simulated log,
on real meal counts (if Catering shares them), and on future dates the kitchen plans for.
"""
import numpy as np
import pandas as pd

from src import config as C
from src.academic_calendar import (academic_phase, is_public_holiday, is_week_of_prayer,
                                   week_of_semester)

RAW_REQUIRED = ["date", "meal", "plan_students", "plates_served"]


def audit(df: pd.DataFrame) -> dict:
    served = pd.to_numeric(df["plates_served"], errors="coerce")
    temp = pd.to_numeric(df.get("temperature_c"), errors="coerce") if "temperature_c" in df else pd.Series(dtype=float)
    return {"rows": len(df), "duplicate_rows": int(df.duplicated().sum()),
            "meal_spellings": int(df["meal"].nunique()),
            "missing_values": {k: int(v) for k, v in df.isna().sum().items() if v},
            "missing_target": int(served.isna().sum()), "negative_target": int((served < 0).sum()),
            "impossible_temperature": int(((temp < 10) | (temp > 45)).sum())}


def tidy_text(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return out.astype(object).where(out.notna(), np.nan)


def parse_dates(s: pd.Series, dayfirst_format="%d/%m/%Y") -> pd.Series:
    """Parse ISO dates and one other explicit format (never let pandas guess day vs month)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    text = s.astype("string").str.strip()
    iso = pd.to_datetime(text.str[:10], format="%Y-%m-%d", errors="coerce")
    other = pd.to_datetime(text.str.split(" ").str[0], format=dayfirst_format, errors="coerce")
    return iso.fillna(other)


def clean(df_raw: pd.DataFrame, date_format="%d/%m/%Y"):
    """Returns (clean_df, cleaning_log)."""
    missing = set(RAW_REQUIRED) - set(df_raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df, log = df_raw.copy(), {"raw_rows": len(df_raw)}
    df["meal"] = tidy_text(df["meal"]).str.lower().replace({"brkfst": "breakfast", "dinner": "supper"})
    df["date"] = parse_dates(df["date"], date_format)
    if "is_raining" in df:
        df["is_raining"] = pd.to_numeric(tidy_text(df["is_raining"]).str.lower().map(
            {"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}), errors="coerce").astype(float)
    for col in ["temperature_c", "plan_students", "plates_served", "plates_prepared",
                "special_diet_served", "leftover_plates"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "temperature_c" in df:
        df.loc[~df["temperature_c"].between(10, 45), "temperature_c"] = np.nan
    # plan_students is a weekly registry number: fill a gap from the same week
    week = df["date"] - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")
    log["filled_plan_students"] = int(df["plan_students"].isna().sum())
    df["plan_students"] = df["plan_students"].fillna(df.groupby(week)["plan_students"].transform("median"))

    before = len(df)
    df = df.drop_duplicates()
    log["removed_duplicates"] = before - len(df)
    before = len(df)
    df = df.drop_duplicates(subset=["date", "meal"], keep="first")
    log["removed_same_meal_twice"] = before - len(df)
    bad_key = df["date"].isna() | ~df["meal"].isin(C.MEALS)
    log["removed_bad_date_or_meal"] = int(bad_key.sum())
    df = df[~bad_key]
    bad_target = (df["plates_served"].isna() | (df["plates_served"] < 0) | df["plan_students"].isna()
                  | (df["plates_served"] > df["plan_students"]))
    log["removed_bad_target"] = int(bad_target.sum())
    df = df[~bad_target].copy()
    df["plates_served"] = df["plates_served"].astype(int)
    log["clean_rows"] = len(df)
    return df.sort_values(["date", "meal"]).reset_index(drop=True), log


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Features known months in advance (works for history and for future dates)."""
    df = df.copy()
    dow = df["date"].dt.day_of_week
    lookup = {d: (academic_phase(d), week_of_semester(d), int(is_week_of_prayer(d)), int(is_public_holiday(d)))
              for d in pd.DatetimeIndex(df["date"].unique())}
    df["day_of_week"] = df["date"].dt.day_name()
    df["academic_phase"] = df["date"].map(lambda d: lookup[d][0])
    df["week_of_semester"] = df["date"].map(lambda d: lookup[d][1])
    df["week_of_prayer"] = df["date"].map(lambda d: lookup[d][2])
    if "public_holiday" not in df or df["public_holiday"].isna().all():
        df["public_holiday"] = df["date"].map(lambda d: lookup[d][3])
    df["is_sabbath"] = (dow == 5).astype(int)
    df["friday_vespers"] = ((dow == 4) & (df["meal"] == "supper")).astype(int)
    df["meal_day"] = df["day_of_week"].str[:3] + " " + df["meal"]
    if "main_dish" in df:
        df["dish_category"] = df["main_dish"].map(C.DISH_CATEGORY)
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Last week's turnout for the same meal and weekday (shift(1): never the row's own answer)."""
    df = df.sort_values(["date", "meal"]).reset_index(drop=True)
    df["turnout_rate"] = df["plates_served"] / df["plan_students"]
    past = df.groupby(["meal", "day_of_week"])["turnout_rate"]
    df["rate_last_week"] = past.shift(1)
    df["rate_4wk_avg"] = past.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    return df


def build_table(df_raw: pd.DataFrame, date_format="%d/%m/%Y"):
    clean_df, log = clean(df_raw, date_format)
    return add_lags(add_calendar(clean_df)), log


def slot_table(slots: pd.DataFrame, meals: pd.DataFrame) -> pd.DataFrame:
    """Arrivals per 30-min slot joined to the meal's features, with last week's slot turnout."""
    cols = ["date", "meal", "day_of_week", "meal_day", "academic_phase", "plan_students", "temperature_c",
            "is_raining", "campus_event", "public_holiday", "is_sabbath", "friday_vespers", "week_of_prayer"]
    s = slots.copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s.merge(meals[cols], on=["date", "meal"], how="inner").sort_values(["date", "meal", "slot"])
    s["slot_rate"] = s["arrivals"] / s["plan_students"]
    s["slot_rate_last_week"] = s.groupby(["meal", "day_of_week", "slot"])["slot_rate"].shift(1)
    s["busy_level"] = np.select([s["arrivals"] >= C.HIGH_ARRIVALS, s["arrivals"] >= C.MEDIUM_ARRIVALS],
                                ["High", "Medium"], default="Low")
    return s.reset_index(drop=True)


def time_split(df: pd.DataFrame, test_weeks=C.TEST_WEEKS):
    cutoff = df["date"].max() - pd.Timedelta(weeks=test_weeks)
    return (df[df["date"] <= cutoff].reset_index(drop=True),
            df[df["date"] > cutoff].reset_index(drop=True))


# ---------------------------------------------------------------------------
# Real meal counts (layout: forms/TEMPLATE_kitchen_records_SIMULATED.csv)
# ---------------------------------------------------------------------------
FORM_COLUMNS = {
    "Date": "date", "Meal": "meal", "Main dish served": "main_dish",
    "Plates prepared (main menu)": "main_prepared", "Plates served (main menu)": "main_served",
    "Special diet plates served": "special_diet_served", "Plates left over (not eaten)": "leftover_plates",
    "Did any dish run out before the end of the meal?": "sold_out",
    "Weather during the meal": "weather", "Any campus event that affected this meal? (optional)": "event_note",
    "Arrivals: first 30 minutes": "slot_1", "Arrivals: second 30 minutes": "slot_2",
    "Arrivals: third 30 minutes": "slot_3", "Arrivals: last 30 minutes": "slot_4",
}


def from_google_form(form_df: pd.DataFrame, plan_students=None, three_meal_share=None,
                     special_diet_students=None, date_format="%d/%m/%Y"):
    """Convert the Form's response sheet (exported as CSV) into (meal_log, slot_counts).
    Registry numbers left as None use the calendar-based estimate for each date (breaks differ!)."""
    from src.simulate import registry_students, special_diet_students as sd_default, three_meal_share as share_default
    missing = [k for k in ["Date", "Meal", "Plates served (main menu)", "Special diet plates served"]
               if k not in form_df.columns]
    if missing:
        raise ValueError(f"This does not match the meal-count template's columns. Missing: {missing}")
    df = form_df.rename(columns=FORM_COLUMNS)
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else np.nan  # noqa: E731
    dates = parse_dates(df["date"], date_format)
    per_date = lambda value, default: [float(value) if value is not None else (  # noqa: E731
        default(d) if pd.notna(d) else np.nan) for d in dates]
    log = pd.DataFrame({
        "date": dates,
        "meal": df["meal"],
        "main_dish": df.get("main_dish", np.nan),
        "plan_students": per_date(plan_students, registry_students),
        "three_meal_share": per_date(three_meal_share, share_default),
        "special_diet_students": per_date(special_diet_students, sd_default),
        "is_raining": df.get("weather", pd.Series("", index=df.index)).astype(str).str.contains(
            "rain", case=False).astype(int),
        "temperature_c": np.nan,
        "campus_event": df.get("event_note", pd.Series("", index=df.index)).fillna("").astype(str)
                          .str.strip().ne("").astype(int),
        "public_holiday": np.nan,
        "plates_served": num("main_served") + num("special_diet_served").fillna(0),
        "special_diet_served": num("special_diet_served"),
        "plates_prepared": num("main_prepared") + num("special_diet_served").fillna(0),
        "leftover_plates": num("leftover_plates"),
        "sold_out": df.get("sold_out", pd.Series("No", index=df.index)).astype(str).str.lower().eq("yes").astype(int),
    })
    slots = []
    for i, r in df.iterrows():
        meal = str(r["meal"]).strip().lower()
        if meal not in C.SLOTS:
            continue
        for k, slot in enumerate(C.SLOTS[meal], start=1):
            v = pd.to_numeric(r.get(f"slot_{k}"), errors="coerce")
            if pd.notna(v):
                slots.append({"date": log.loc[i, "date"], "meal": meal, "slot": slot, "arrivals": int(v)})
    return log, pd.DataFrame(slots, columns=["date", "meal", "slot", "arrivals"])
