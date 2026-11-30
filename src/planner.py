"""
KitchenPlanner: turns upcoming dates into kitchen decisions.

For every meal it gives: expected plates, a likely range, how many plates to cook (main menu
and special diet, chosen from the cost of waste vs shortage), and how many serving lines to
open in each 30-minute slot.
"""
import json
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src import weather
from src.academic_calendar import is_public_holiday
from src.data_prep import add_calendar
from src.simulate import registry_students, special_diet_students, three_meal_share


def tau_from_costs(waste_cost: float, shortage_cost: float) -> float:
    """Newsvendor rule: cook the demand quantile tau = shortage / (shortage + waste)."""
    return shortage_cost / (shortage_cost + waste_cost)


class KitchenPlanner:
    def __init__(self):
        self.plates_model = joblib.load(C.PLATES_MODEL_PATH)
        self.staffing_model = joblib.load(C.STAFFING_MODEL_PATH) if C.STAFFING_MODEL_PATH.exists() else None
        self.meta = json.loads(C.METADATA_PATH.read_text())
        self.buffer = {float(k): v for k, v in self.meta["buffer_ratios"].items()}
        self.history = pd.read_csv(C.CLEAN_PATH, parse_dates=["date"])
        self.slot_history = (pd.read_csv(C.SLOT_TABLE_PATH, parse_dates=["date"])
                             if C.SLOT_TABLE_PATH.exists() else None)

    @property
    def history_end(self):
        return self.history["date"].max()

    def ratio(self, q: float) -> float:
        """actual/forecast at quantile q of past unseen-week errors (nearest 5 % step)."""
        return self.buffer[min(self.buffer, key=lambda k: abs(k - q))]

    # ------------------------------------------------------------------ inputs
    def default_conditions(self, dates, forecast=None) -> pd.DataFrame:
        """One row per date with sensible defaults the kitchen can edit."""
        fc = {} if forecast is None else {r.date: r for r in forecast.itertuples()}
        rows = []
        for d in pd.DatetimeIndex(dates):
            if d in fc:
                rain, temp, source = fc[d].rain_mm >= C.RAIN_THRESHOLD_MM, fc[d].temperature_c, "forecast"
            else:
                n = weather.normals(d)
                rain, temp, source = False, n["temperature_c"], "typical for the month"
            rows.append({"date": d, "plan_students": registry_students(d),
                         "three_meal_share": three_meal_share(d), "special_diet_students": special_diet_students(d),
                         "is_raining": bool(rain), "temperature_c": round(float(temp), 1),
                         "campus_event": False, "public_holiday": is_public_holiday(d), "weather_source": source})
        return pd.DataFrame(rows)

    def _meal_rows(self, conditions: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for c in conditions.itertuples():
            for meal in C.MEALS:
                main, special_dish, category = C.MENU[meal][c.date.day_of_week]
                rows.append({"date": c.date, "meal": meal, "main_dish": main, "special_diet_dish": special_dish,
                             "plan_students": float(c.plan_students), "three_meal_share": float(c.three_meal_share),
                             "special_diet_students": int(c.special_diet_students),
                             "is_raining": int(bool(c.is_raining)), "temperature_c": float(c.temperature_c),
                             "campus_event": int(bool(c.campus_event)), "public_holiday": int(bool(c.public_holiday))})
        df = add_calendar(pd.DataFrame(rows))
        hist = self.history.dropna(subset=["turnout_rate"])
        last, avg4 = [], []
        for r in df.itertuples():   # only weeks that are already in the past may be used
            past = hist[(hist["meal"] == r.meal) & (hist["day_of_week"] == r.day_of_week)
                        & (hist["date"] <= r.date - timedelta(days=7))]["turnout_rate"]
            last.append(past.iloc[-1] if len(past) else np.nan)
            avg4.append(past.iloc[-4:].mean() if len(past) else np.nan)
        df["rate_last_week"], df["rate_4wk_avg"] = last, avg4
        return df

    # ------------------------------------------------------------------ outputs
    def plan(self, conditions: pd.DataFrame, tau: float) -> pd.DataFrame:
        rows = self._meal_rows(conditions)
        X = rows[C.FEATURES]
        cap = rows["plan_students"].to_numpy(float)
        point = np.clip(self.plates_model.predict(X), 0, cap)
        tau_used = min(self.buffer, key=lambda k: abs(k - tau))
        cook_total = np.ceil(np.minimum(point * self.ratio(tau_used), cap))

        sd_rate = np.array([self.meta["special_diet_rates"].get(f"{m}|{p}", np.nan)
                            for m, p in zip(rows["meal"], rows["academic_phase"])])
        sd_expected = np.nan_to_num(sd_rate * rows["special_diet_students"].to_numpy(float))
        out = rows[["date", "meal", "meal_day", "academic_phase", "main_dish", "special_diet_dish",
                    "plan_students", "is_raining", "campus_event"]].copy()
        out["expected_plates"] = np.round(point).astype(int)
        out["likely_low"] = np.floor(point * min(self.ratio(0.1), 1)).astype(int)
        out["likely_high"] = np.ceil(np.minimum(point * max(self.ratio(0.9), 1), cap)).astype(int)
        out["cook_special_diet"] = np.ceil(sd_expected * C.SPECIAL_DIET_BUFFER).astype(int)
        out["cook_main_menu"] = np.maximum(cook_total - sd_expected, 0).round().astype(int)
        out["cook_total"] = out["cook_main_menu"] + out["cook_special_diet"]
        out["tau_used"] = tau_used
        staffing = self.staffing(rows)
        if staffing is not None:
            peak = staffing.groupby(["date", "meal"]).agg(
                peak_lines=("serving_lines", "max"),
                busiest_slot=("busy_score", lambda s: staffing.loc[s.idxmax(), "slot"]))
            out = out.merge(peak.reset_index(), on=["date", "meal"], how="left")
        return out

    def staffing(self, meal_rows: pd.DataFrame):
        """Busy level and serving lines for every 30-minute slot (None if no staffing model)."""
        if self.staffing_model is None:
            return None
        rows = []
        for r in meal_rows.itertuples():
            for slot in C.SLOTS[r.meal]:
                lag = np.nan
                if self.slot_history is not None:
                    past = self.slot_history[(self.slot_history["meal"] == r.meal) & (self.slot_history["slot"] == slot)
                                             & (self.slot_history["day_of_week"] == r.day_of_week)
                                             & (self.slot_history["date"] <= r.date - timedelta(days=7))]
                    lag = past["slot_rate"].iloc[-1] if len(past) else np.nan
                rows.append({**{c: getattr(r, c) for c in C.SLOT_FEATURES if c not in ("slot", "slot_rate_last_week")},
                             "date": r.date, "slot": slot, "slot_rate_last_week": lag})
        s = pd.DataFrame(rows)
        s["busy_level"] = self.staffing_model.predict(s[C.SLOT_FEATURES])
        if hasattr(self.staffing_model, "predict_proba"):
            p = pd.DataFrame(self.staffing_model.predict_proba(s[C.SLOT_FEATURES]),
                             columns=self.staffing_model.classes_)
            s["busy_score"] = p.get("Medium", 0) + 2 * p.get("High", 0)
        else:
            s["busy_score"] = s["busy_level"].map({"Low": 0, "Medium": 1, "High": 2})
        s["serving_lines"] = s["busy_level"].map(C.SERVING_LINES)
        return s[["date", "meal", "slot", "busy_level", "busy_score", "serving_lines"]]

    def staffing_for(self, conditions: pd.DataFrame):
        return self.staffing(self._meal_rows(conditions))
