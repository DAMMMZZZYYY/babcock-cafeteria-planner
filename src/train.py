"""
Training script (Week 4: "production-minded ML script"). Same method as the Colab notebook.

    python -m src.train                 # simulated history up to yesterday
    python -m src.train --real          # retrain on real meal counts uploaded in the app

Steps: load -> audit -> clean -> features -> time split -> tune every model with
GridSearchCV + TimeSeriesSplit -> pick by CV score -> test once -> cook-quantity models ->
special-diet rates -> serving-line staffing classifier -> refit on all data -> save.
"""
import json
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, mean_absolute_error,
                             mean_pinball_loss, mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score

from src import config as C
from src import weather
from src.data_prep import audit, build_table, slot_table, time_split
from src.models import classifier_candidates, quantile_model, regression_candidates
from src import simulate as sim_module
from src.simulate import make_messy, simulate


def regression_scores(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred)),
            "WAPE %": float(100 * np.abs(y_true - y_pred).sum() / y_true.sum()),
            "bias": float(np.mean(y_pred - y_true))}


def plan_costs(actual, cooked, waste_cost=C.WASTE_COST, shortage_cost=C.SHORTAGE_COST) -> dict:
    actual, cooked = np.asarray(actual, float), np.asarray(cooked, float)
    waste, short = np.clip(cooked - actual, 0, None), np.clip(actual - cooked, 0, None)
    return {"plates wasted": int(waste.sum()), "plates short": int(short.sum()),
            "meals with a shortage %": round(100 * float((short > 0).mean()), 1),
            "cost (naira)": int(waste.sum() * waste_cost + short.sum() * shortage_cost)}


def out_of_fold_ratios(model, X, y, cv):
    """actual / forecast on each validation fold: how wrong the model is on unseen weeks."""
    ratios = []
    for tr, va in cv.split(X):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        ratios.append(y.iloc[va].to_numpy(float) / np.clip(m.predict(X.iloc[va]), 1, None))
    return np.concatenate(ratios)


def make_cv(n_rows):
    return TimeSeriesSplit(n_splits=C.CV_SPLITS, test_size=max(n_rows // (2 * C.CV_SPLITS), 1))


def short_params(params):
    return {k.split("__")[-1]: v for k, v in params.items()}


def load_data(source):
    if source == "real":
        if not C.REAL_LOG_PATH.exists():
            raise FileNotFoundError("No real records uploaded yet (data/real/meal_log_real.csv).")
        raw = pd.read_csv(C.REAL_LOG_PATH)
        slots = pd.read_csv(C.REAL_SLOT_PATH) if C.REAL_SLOT_PATH.exists() else pd.DataFrame(
            columns=["date", "meal", "slot", "arrivals"])
        return raw, slots
    log, slots = simulate()
    raw = make_messy(log)
    C.RAW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(C.RAW_LOG_PATH, index=False)
    slots.to_csv(C.SLOT_PATH, index=False)
    return raw, slots


def fill_weather(df):
    """Real records: take temperature (and missing rain) from the real weather history."""
    wx = weather.history(df["date"].min(), df["date"].max())
    if wx is None:
        return df
    df = df.merge(wx, on="date", how="left", suffixes=("", "_wx"))
    df["temperature_c"] = df["temperature_c"].fillna(df["temperature_c_wx"])
    df["is_raining"] = df["is_raining"].fillna((df["rain_mm"] >= C.RAIN_THRESHOLD_MM).astype(float))
    return df.drop(columns=["temperature_c_wx", "rain_mm"])


def main(source="simulated", verbose=True):
    start = time.time()
    say = print if verbose else (lambda *a, **k: None)
    for folder in (C.MODELS_DIR, C.REPORTS_DIR, C.FIGURES_DIR, C.CLEAN_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)

    # 1. Data --------------------------------------------------------------------
    raw, slots = load_data(source)
    data_audit = audit(raw)
    df, cleaning_log = build_table(raw)
    if source == "real":
        df = fill_weather(df)
        weeks = (df["date"].max() - df["date"].min()).days // 7
        if weeks < C.MIN_REAL_WEEKS:
            raise ValueError(f"Only {weeks} weeks of real records; need at least {C.MIN_REAL_WEEKS}.")
        test_weeks = max(2, weeks // 4)
    else:
        test_weeks = C.TEST_WEEKS
    df.to_csv(C.CLEAN_PATH, index=False)
    train, test = time_split(df, test_weeks)
    X_train, y_train = train[C.FEATURES], train[C.TARGET]
    X_test, y_test = test[C.FEATURES], test[C.TARGET]
    cv = make_cv(len(train))
    say(f"Data ({source}): {df.date.min().date()} -> {df.date.max().date()}, {len(df):,} meals | "
        f"test = last {test_weeks} weeks ({len(test):,} meals)")

    # 2. Plates per meal ----------------------------------------------------------
    rows, fitted, searches = [], {}, {}
    for name, (model, grid) in regression_candidates().items():
        if grid:
            search = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
            search.fit(X_train, y_train)
            best, cv_mae, params = search.best_estimator_, -search.best_score_, search.best_params_
            searches[name] = search
        else:
            cv_mae = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error").mean()
            best, params = clone(model).fit(X_train, y_train), {}
        fitted[name] = best
        scores = regression_scores(y_test, best.predict(X_test))
        rows.append({"model": name, "CV MAE": float(cv_mae),
                     "train MAE": float(mean_absolute_error(y_train, best.predict(X_train))),
                     **{f"test {k}": v for k, v in scores.items()}, "best params": json.dumps(short_params(params))})
        say(f"  {name:28s} CV MAE {cv_mae:7.1f} | test MAE {scores['MAE']:7.1f}")
    results = pd.DataFrame(rows).sort_values("CV MAE").reset_index(drop=True)
    best_name = results.loc[0, "model"]
    best_model = fitted[best_name]
    test_pred = best_model.predict(X_test)
    say(f"Chosen by cross-validation: {best_name}")

    def scores_by(column):
        return pd.DataFrame({g: regression_scores(y_test[test[column] == g], test_pred[(test[column] == g).to_numpy()])
                             for g in test[column].unique()}).T

    imp = permutation_importance(best_model, X_test, y_test, scoring="neg_mean_absolute_error",
                                 n_repeats=5, random_state=C.SEED, n_jobs=-1)
    importance = pd.DataFrame({"feature": C.FEATURES, "MAE increase": imp.importances_mean}).sort_values(
        "MAE increase", ascending=False)

    # 3. How much to cook ----------------------------------------------------------
    # Method used by the app: the chosen model's forecast x an error buffer. The buffer is the
    # tau-quantile of actual/forecast on the cross-validation folds (weeks the model had not seen).
    ratios = out_of_fold_ratios(best_model, X_train, y_train, cv)
    ratio_q = {round(q, 2): float(np.quantile(ratios, q)) for q in np.arange(0.05, 0.951, 0.05)}
    gb_params = short_params(searches["Gradient Boosting"].best_params_)
    tau = C.SHORTAGE_COST / (C.SHORTAGE_COST + C.WASTE_COST)
    cook_rows = []
    if "plates_prepared" in test and test["plates_prepared"].notna().any():
        cook_rows.append({"plan": "Kitchen's current method", **plan_costs(y_test, test["plates_prepared"].fillna(0))})
    cook_rows.append({"plan": f"Cook the forecast ({best_name})", **plan_costs(y_test, test_pred)})
    test_quantiles = {}
    for q in C.QUANTILES:
        cook = np.ceil(test_pred * ratio_q[q])
        test_quantiles[q] = cook
        if q >= 0.5:
            cook_rows.append({"plan": f"Forecast + buffer, tau = {q}", **plan_costs(y_test, cook),
                              "coverage %": round(100 * float(np.mean(y_test <= cook)), 1),
                              "pinball loss": round(float(mean_pinball_loss(y_test, cook, alpha=q)), 1)})
    for q in (0.6, 0.8):   # comparison: gradient-boosting quantile models (as in the notebook)
        cook = np.ceil(quantile_model(q, gb_params).fit(X_train, y_train).predict(X_test))
        cook_rows.append({"plan": f"GB quantile model, tau = {q}", **plan_costs(y_test, cook),
                          "coverage %": round(100 * float(np.mean(y_test <= cook)), 1),
                          "pinball loss": round(float(mean_pinball_loss(y_test, cook, alpha=q)), 1)})
    cook_table = pd.DataFrame(cook_rows)

    # 4. Special diet -----------------------------------------------------------------
    def sd_rates(data):
        rate = (data["special_diet_served"] / data["special_diet_students"]).groupby(
            [data["meal"], data["academic_phase"]]).mean()
        return {f"{m}|{p}": float(v) for (m, p), v in rate.items() if np.isfinite(v)}

    sd_train = sd_rates(train)
    sd_pred = np.array([sd_train.get(f"{m}|{p}", np.nan) for m, p in zip(test["meal"], test["academic_phase"])]) \
        * test["special_diet_students"].to_numpy(float)
    ok = np.isfinite(sd_pred) & test["special_diet_served"].notna().to_numpy()
    sd_mae = float(mean_absolute_error(test["special_diet_served"][ok], sd_pred[ok])) if ok.any() else None

    # 5. Serving-line staffing (busy level per 30-minute slot) ---------------------------
    staffing = {"available": False}
    crowd = slot_table(slots, df) if len(slots) else pd.DataFrame()
    clf_results, best_clf, curves = pd.DataFrame(), None, {}
    if len(crowd) > 200 and crowd["busy_level"].nunique() >= 2:
        cutoff = test["date"].min()
        c_train, c_test = crowd[crowd["date"] < cutoff].reset_index(drop=True), crowd[crowd["date"] >= cutoff].reset_index(drop=True)
        c_cv = make_cv(len(c_train))
        c_rows, c_fitted = [], {}
        for name, (model, grid) in classifier_candidates().items():
            s = GridSearchCV(model, grid, cv=c_cv, scoring="f1_macro", n_jobs=-1, return_train_score=True)
            s.fit(c_train[C.SLOT_FEATURES], c_train["busy_level"])
            c_fitted[name] = s.best_estimator_
            pred = s.best_estimator_.predict(c_test[C.SLOT_FEATURES])
            c_rows.append({"model": name, "CV macro F1": float(s.best_score_),
                           "train macro F1": float(s.cv_results_["mean_train_score"][s.best_index_]),
                           "test macro F1": float(f1_score(c_test["busy_level"], pred, average="macro")),
                           "best params": json.dumps(short_params(s.best_params_))})
            if name in ("KNN", "Decision Tree"):
                res = pd.DataFrame(s.cv_results_)
                param = [c for c in res.columns if c.startswith("param_model__")][0]
                curves[name] = [{"value": str(v), "validation": float(a), "training": float(b)}
                                for v, a, b in zip(res[param], res["mean_test_score"], res["mean_train_score"])]
            say(f"  {name:28s} CV F1 {s.best_score_:.3f} | test F1 {c_rows[-1]['test macro F1']:.3f}")
        clf_results = pd.DataFrame(c_rows).sort_values("CV macro F1", ascending=False).reset_index(drop=True)
        best_clf_name = clf_results.loc[0, "model"]
        best_clf = c_fitted[best_clf_name]
        c_pred = best_clf.predict(c_test[C.SLOT_FEATURES])
        staffing = {"available": True, "model": best_clf_name,
                    "test_F1": float(f1_score(c_test["busy_level"], c_pred, average="macro")),
                    "confusion": confusion_matrix(c_test["busy_level"], c_pred, labels=C.LEVELS).tolist(),
                    "report": classification_report(c_test["busy_level"], c_pred, labels=C.LEVELS,
                                                    output_dict=True, zero_division=0)}
        say(f"Staffing model: {best_clf_name}")
        crowd.to_csv(C.SLOT_TABLE_PATH, index=False)

    # 6. Save reports --------------------------------------------------------------------
    preds = test[["date", "meal", "meal_day", "academic_phase", C.TARGET]].copy()
    preds["forecast"] = test_pred.round(1)
    preds["plates_prepared"] = test.get("plates_prepared")
    for q, v in test_quantiles.items():
        preds[f"q{q}"] = v
    results.to_csv(C.REPORTS_DIR / "regression_results.csv", index=False)
    preds.to_csv(C.REPORTS_DIR / "test_predictions.csv", index=False)
    scores_by("meal").to_csv(C.REPORTS_DIR / "scores_by_meal.csv")
    scores_by("academic_phase").to_csv(C.REPORTS_DIR / "scores_by_phase.csv")
    importance.to_csv(C.REPORTS_DIR / "feature_importance.csv", index=False)
    cook_table.to_csv(C.REPORTS_DIR / "cook_table.csv", index=False)
    clf_results.to_csv(C.REPORTS_DIR / "classifier_results.csv", index=False)
    (C.REPORTS_DIR / "tuning_curves.json").write_text(json.dumps(curves, indent=1))
    (C.REPORTS_DIR / "data_audit.json").write_text(json.dumps(
        {"audit": data_audit, "cleaning": cleaning_log}, indent=1, default=str))

    # 7. Deploy: refit the chosen settings on ALL data (test metrics above stay honest) ---
    X_all, y_all = df[C.FEATURES], df[C.TARGET]
    joblib.dump(clone(best_model).fit(X_all, y_all), C.PLATES_MODEL_PATH)
    # The deployed buffer is re-learned from unseen-week errors across ALL the data (incl. the test weeks),
    # just as the deployed model is refit on all data; the test table above used the training buffer only.
    deploy_ratios = out_of_fold_ratios(best_model, X_all, y_all, make_cv(len(df)))
    ratio_q = {round(q, 2): float(np.quantile(deploy_ratios, q)) for q in np.arange(0.05, 0.951, 0.05)}
    if C.QUANTILE_MODELS_PATH.exists():
        C.QUANTILE_MODELS_PATH.unlink()   # replaced by the forecast + buffer method
    if best_clf is not None:
        joblib.dump(clone(best_clf).fit(crowd[C.SLOT_FEATURES], crowd["busy_level"]), C.STAFFING_MODEL_PATH)
    elif C.STAFFING_MODEL_PATH.exists():
        C.STAFFING_MODEL_PATH.unlink()   # an old staffing model would not match the new data

    metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"), "source": source,
        "sklearn": sklearn.__version__, "history": [str(df.date.min().date()), str(df.date.max().date())],
        "meals": int(len(df)), "test_period": [str(test.date.min().date()), str(test.date.max().date())],
        "plates_model": {"name": best_name, "test": regression_scores(y_test, test_pred),
                         "cv_MAE": float(results.loc[0, "CV MAE"]),
                         "params": json.loads(results.loc[0, "best params"])},
        "baseline_test_MAE": {r["model"]: r["test MAE"] for _, r in results.iterrows()
                              if r["model"] in ("Seasonal naive (last week)", "Historical average")},
        "gb_params": gb_params, "tau_default": tau, "buffer_ratios": {str(k): v for k, v in ratio_q.items()},
        "special_diet_rates": sd_rates(df),
        "special_diet_test_MAE": sd_mae, "staffing": staffing,
        "survey_responses": (sim_module.CALIBRATION or {}).get("responses") if source == "simulated" else None,
    }
    C.METADATA_PATH.write_text(json.dumps(metadata, indent=1, default=str))

    try:
        from src import plots
        plots.make_all_figures()
    except ImportError as exc:
        say(f"Skipped figures ({exc})")
    say(f"Saved models to {C.MODELS_DIR} | done in {time.time() - start:.0f}s")
    return metadata


if __name__ == "__main__":
    main("real" if "--real" in sys.argv else "simulated")
