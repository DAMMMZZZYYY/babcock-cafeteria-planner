"""
Export the trained models and planning data for the website (web/), which runs the models in
the browser, so it can be hosted as a static site on Vercel.

    python -m src.export_web

Writes web/data/model.json (preprocessing, every tree of the plates model, the staffing
classifier, calendar and head-count rules, recent turnout history, results) and copies the
report figures to web/figures/.
"""
import json
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from src import academic_calendar as cal
from src import config as C
from src import simulate as S
from src import weather
from src.models import TurnoutRegressor

WEB_DIR = C.PROJECT_ROOT / "web"
REPO_URL = "https://github.com/DAMMMZZZYYY/babcock-cafeteria-planner"


def _py(x):
    """numpy -> plain Python for JSON."""
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return [_py(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    return x


def export_preprocessor(ct) -> dict:
    out = {}
    for name, step, cols in ct.transformers_:
        if name == "num":
            imp, sc = step.named_steps["impute"], step.named_steps["scale"]
            out["num"] = {"cols": list(cols), "fill": _py(imp.statistics_), "mean": _py(sc.mean_), "scale": _py(sc.scale_)}
        elif name == "bin":
            out["bin"] = {"cols": list(cols), "fill": _py(step.statistics_)}
        elif name == "cat":
            imp, oh = step.named_steps["impute"], step.named_steps["onehot"]
            out["cat"] = {"cols": list(cols), "fill": [str(v) for v in imp.statistics_],
                          "categories": [[str(v) for v in c] for c in oh.categories_]}
    return out


def export_estimator(model) -> dict:
    if isinstance(model, HistGradientBoostingRegressor):
        trees = []
        for (pred,) in model._predictors:
            n = pred.nodes
            trees.append({"f": _py(n["feature_idx"]), "t": _py(n["num_threshold"]), "m": _py(n["missing_go_to_left"]),
                          "l": _py(n["left"]), "r": _py(n["right"]), "v": _py(n["value"]), "leaf": _py(n["is_leaf"])})
        return {"kind": "hgb", "baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}
    if isinstance(model, (RandomForestRegressor, DecisionTreeRegressor)):
        estimators = model.estimators_ if isinstance(model, RandomForestRegressor) else [model]
        trees = [{"l": _py(e.tree_.children_left), "r": _py(e.tree_.children_right), "f": _py(e.tree_.feature),
                  "t": _py(e.tree_.threshold), "v": _py(e.tree_.value[:, 0, 0])} for e in estimators]
        return {"kind": "forest", "trees": trees}
    if isinstance(model, (LinearRegression, Ridge)):
        return {"kind": "linear", "coef": _py(model.coef_), "intercept": float(model.intercept_)}
    raise TypeError(f"Cannot export {type(model).__name__} to the website")


def export_plates_model(m) -> dict:
    if not isinstance(m, TurnoutRegressor):
        raise TypeError("The website expects the turnout-rate model")
    pipe = m.estimator_
    return {"population": m.population, "prep": export_preprocessor(pipe.named_steps["prep"]),
            "estimator": export_estimator(pipe.named_steps["model"])}


def export_staffing_model(pipe) -> dict:
    model = pipe.named_steps["model"]
    if not isinstance(model, LogisticRegression):
        raise TypeError(f"The website supports a Logistic Regression staffing model, not {type(model).__name__}")
    return {"prep": export_preprocessor(pipe.named_steps["prep"]), "classes": [str(c) for c in model.classes_],
            "coef": _py(model.coef_), "intercept": _py(model.intercept_)}


def recent_history(n=8) -> dict:
    """Last n turnout rates per (meal, weekday) and per (meal, weekday, slot): the lag features."""
    h = pd.read_csv(C.CLEAN_PATH, parse_dates=["date"]).dropna(subset=["turnout_rate"]).sort_values("date")
    rates = {f"{m}|{d}": [[str(r.date.date()), float(r.turnout_rate)] for r in g.tail(n).itertuples()]
             for (m, d), g in h.groupby(["meal", "day_of_week"])}
    slots = {}
    if C.SLOT_TABLE_PATH.exists():
        s = pd.read_csv(C.SLOT_TABLE_PATH, parse_dates=["date"]).dropna(subset=["slot_rate"]).sort_values("date")
        slots = {f"{m}|{d}|{sl}": [[str(r.date.date()), float(r.slot_rate)] for r in g.tail(n).itertuples()]
                 for (m, d, sl), g in s.groupby(["meal", "day_of_week", "slot"])}
    return {"end": str(h["date"].max().date()), "rates": rates, "slot_rates": slots}


def records(path, **kw):
    return json.loads(pd.read_csv(path, **kw).to_json(orient="records")) if path.exists() else []


def survey_summary() -> dict:
    if not C.SURVEY_PATH.exists():
        return {}
    from src import survey as SV
    s = SV.load()
    on = s[s["plan"].isin(["3 meals a day", "2 meals a day"])]
    calj = json.loads(C.CALIBRATION_PATH.read_text()) if C.CALIBRATION_PATH.exists() else {}
    return {
        "responses": int(len(s)), "plan_counts": _py(s["plan"].value_counts().to_dict()),
        "two_meal_share": float((on["plan"] == "2 meals a day").mean()),
        "days": {m: float(on[f"days_{m}"].mean()) for m in C.MEALS},
        "two_meal_lunch_rate": float(on.loc[on["plan"] == "2 meals a day", "days_lunch"].mean() / 7),
        "weekend": {day: {m: float(on[day].dropna().astype(str).str.contains(m.capitalize()).mean()) for m in C.MEALS}
                    for day in ("saturday", "sunday")},
        "exam": _py(on["exam"].value_counts().to_dict()), "rain_mean": float(on["rain"].mean()),
        "dish_scores": calj.get("dish_scores", {}),
        "changes": [
            ["On the 3-meal plan", S.PRIOR["three_meal_share"], calj.get("three_meal_share")],
            ["2-meal turnout: breakfast", S.PRIOR["r2"]["breakfast"], calj.get("r2", {}).get("breakfast")],
            ["2-meal turnout: lunch", S.PRIOR["r2"]["lunch"], calj.get("r2", {}).get("lunch")],
            ["2-meal turnout: supper", S.PRIOR["r2"]["supper"], calj.get("r2", {}).get("supper")],
            ["Saturday lunch effect", S.PRIOR["day_effect"].get("lunch|5", 1.0), calj.get("day_effect", {}).get("lunch|5")],
            ["Sunday supper effect", S.PRIOR["day_effect"].get("supper|6", 1.0), calj.get("day_effect", {}).get("supper|6")],
            ["Exam-week effect", 1.0, calj.get("exam_effect")],
            ["Rain effect", S.PRIOR["rain_effect"], calj.get("rain_effect")]],
    }


def main():
    meta = json.loads(C.METADATA_PATH.read_text())
    data = {
        "meta": {k: meta[k] for k in ("trained_at", "source", "history", "meals", "test_period", "plates_model",
                                      "baseline_test_MAE", "tau_default", "survey_responses") if k in meta}
                | {"staffing_model": meta["staffing"].get("model"), "staffing_F1": meta["staffing"].get("test_F1"),
                   "repo": REPO_URL},
        "config": {"meals": C.MEALS, "slots": C.SLOTS, "meal_times": C.MEAL_TIMES, "days": C.DAYS,
                   "phase_labels": C.PHASE_LABELS, "menu": {m: {str(d): list(v) for d, v in days.items()}
                                                            for m, days in C.MENU.items()},
                   "levels": C.LEVELS, "serving_lines": C.SERVING_LINES, "high_arrivals": C.HIGH_ARRIVALS,
                   "medium_arrivals": C.MEDIUM_ARRIVALS, "rain_threshold_mm": C.RAIN_THRESHOLD_MM,
                   "waste_cost": C.WASTE_COST, "shortage_cost": C.SHORTAGE_COST,
                   "special_diet_buffer": C.SPECIAL_DIET_BUFFER, "latitude": C.LATITUDE, "longitude": C.LONGITUDE,
                   "features": C.FEATURES, "slot_features": C.SLOT_FEATURES},
        "calendar": {"eid": sorted(str(d) for d in cal.EID_HOLIDAYS), "week_of_prayer": list(cal.WEEK_OF_PRAYER)},
        "registry": {"base": S.BASE_PLAN_STUDENTS, "growth": _py(S.GROWTH), "breaks": S.BREAK_STUDENTS,
                     "three_meal_share": _py(S.SHARE_3MEAL), "special_share": S.SPECIAL_SHARE,
                     "special_counts": _py(S.SPECIAL_DIET)},
        "normals": {str(m): weather.normals(f"2025-{m:02d}-15") for m in range(1, 13)},
        "plates_model": export_plates_model(joblib.load(C.PLATES_MODEL_PATH)),
        "staffing_model": (export_staffing_model(joblib.load(C.STAFFING_MODEL_PATH))
                           if C.STAFFING_MODEL_PATH.exists() else None),
        "buffer": meta["buffer_ratios"], "special_diet_rates": meta["special_diet_rates"],
        "history": recent_history(),
        "reports": {"regression": records(C.REPORTS_DIR / "regression_results.csv"),
                    "cook": records(C.REPORTS_DIR / "cook_table.csv"),
                    "classifier": records(C.REPORTS_DIR / "classifier_results.csv"),
                    "by_meal": records(C.REPORTS_DIR / "scores_by_meal.csv"),
                    "by_phase": records(C.REPORTS_DIR / "scores_by_phase.csv"),
                    "importance": records(C.REPORTS_DIR / "feature_importance.csv"),
                    "staffing": meta["staffing"],
                    "audit": json.loads((C.REPORTS_DIR / "data_audit.json").read_text())},
        "survey": survey_summary(),
    }
    (WEB_DIR / "data").mkdir(parents=True, exist_ok=True)
    out = WEB_DIR / "data" / "model.json"
    out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False, default=str))
    (WEB_DIR / "figures").mkdir(exist_ok=True)
    for png in C.FIGURES_DIR.glob("*.png"):
        shutil.copy(png, WEB_DIR / "figures" / png.name)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB) and {len(list(C.FIGURES_DIR.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
