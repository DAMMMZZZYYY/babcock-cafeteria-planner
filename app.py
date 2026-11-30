"""
Babcock Cafeteria Planner - Streamlit app for the campus kitchen.

    streamlit run app.py

Pages
  Weekly plan          plates to cook and serving lines for the coming days
  Plan one meal        one meal in detail, with what-if scenarios
  Model performance    honest test results against baselines and the kitchen's current method
  Data & real records  explore the data, check its quality, upload real meal counts if Catering shares them
  About                problem, method, what is real vs simulated, limitations
"""
import json
from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src import weather
from src.academic_calendar import academic_phase, week_of_semester
from src.planner import KitchenPlanner, tau_from_costs

st.set_page_config(page_title="Babcock Cafeteria Planner", page_icon="🍲", layout="wide")

BLUE, ORANGE, AQUA, GREY, INK2, AXIS = "#2a78d6", "#eb6834", "#1baf7a", "#d3d2cb", "#52514e", "#c3c2b7"
MEAL_COLORS = alt.Scale(domain=C.MEALS, range=[BLUE, ORANGE, AQUA])
LEVEL_COLORS = alt.Scale(domain=C.LEVELS, range=["#86b6ef", "#2a78d6", "#104281"])   # ordinal blue ramp


# ---------------------------------------------------------------------------
# Loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_planner() -> KitchenPlanner:
    if not (C.PLATES_MODEL_PATH.exists() and C.METADATA_PATH.exists() and C.CLEAN_PATH.exists()):
        with st.spinner("First run: building the dataset and training the models (about 2 minutes)..."):
            from src import train
            train.main(verbose=False)
    return KitchenPlanner()


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def get_forecast():
    return weather.forecast(16)


@st.cache_data(show_spinner=False)
def load_reports(trained_at: str) -> dict:
    r = C.REPORTS_DIR
    read = lambda name: pd.read_csv(r / name) if (r / name).exists() else pd.DataFrame()  # noqa: E731
    return {"reg": read("regression_results.csv"), "pred": read("test_predictions.csv"),
            "by_meal": read("scores_by_meal.csv"), "by_phase": read("scores_by_phase.csv"),
            "imp": read("feature_importance.csv"), "cook": read("cook_table.csv"),
            "clf": read("classifier_results.csv"),
            "curves": json.loads((r / "tuning_curves.json").read_text()) if (r / "tuning_curves.json").exists() else {},
            "audit": json.loads((r / "data_audit.json").read_text()) if (r / "data_audit.json").exists() else {}}


def chart(c):
    st.altair_chart(c, width="stretch")


def table(df, **kw):
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def hbar(df, y, x, x_title, highlight=None, fmt=",.0f", sort="-x"):
    data = df.copy()
    data["_c"] = BLUE if highlight is None else np.where(data[y] == highlight, BLUE, GREY)
    top = float(data[x].max()) if len(data) else 1.0
    base = alt.Chart(data).encode(
        y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(domain=[0, top * 1.18], nice=False),
                axis=alt.Axis(tickCount=5)),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=fmt)])
    return (base.mark_bar(cornerRadiusEnd=4, height=18).encode(color=alt.Color("_c:N", scale=None))
            + base.mark_text(align="left", dx=4, color=INK2).encode(text=alt.Text(f"{x}:Q", format=fmt))
            ).properties(height=34 * len(data) + 20)


def short_dish(text, n=42):
    return text if len(text) <= n else text[: n - 1] + "…"


# ---------------------------------------------------------------------------
# Page: weekly plan
# ---------------------------------------------------------------------------
def page_week(planner: KitchenPlanner, tau: float):
    st.title("Weekly kitchen plan")
    fc = get_forecast()
    st.caption("Every meal for the coming days, with the BUSA menu, the weather forecast for Ilishan-Remo "
               "and the expected head-count already filled in. Change anything you know better; the plan "
               "updates immediately.")
    c1, c2, c3 = st.columns([1, 1, 2])
    start = c1.date_input("First day", value=date.today() + timedelta(days=1))
    days = c2.slider("Number of days", 1, 14, 7)
    c3.caption(f"📅 {C.PHASE_LABELS[academic_phase(start)]}, week {week_of_semester(start)} of the semester  \n"
               f"🌦️ Weather: {'live forecast' if fc is not None else 'offline, so typical values for the month are used'}  \n"
               f"🗂️ Records up to {planner.history_end:%d %b %Y}")

    cond = planner.default_conditions(pd.date_range(start, periods=days), fc)
    view = pd.DataFrame({
        "Day": cond["date"].dt.strftime("%a %d %b"),
        "Students on plan": cond["plan_students"], "On 3-meal plan %": (cond["three_meal_share"] * 100).round(),
        "Special diet": cond["special_diet_students"], "Rain": cond["is_raining"],
        "Temp °C": cond["temperature_c"], "Campus event": cond["campus_event"],
        "Public holiday": cond["public_holiday"], "Weather source": cond["weather_source"]})
    with st.expander("Conditions for each day (edit to match what you know)", expanded=False):
        edited = st.data_editor(
            view, key=f"cond-{start}-{days}", hide_index=True, width="stretch",
            disabled=["Day", "Weather source"],
            column_config={
                "Students on plan": st.column_config.NumberColumn(min_value=0, max_value=30000, step=50,
                                                                  help="Students on a meal plan who are on campus"),
                "On 3-meal plan %": st.column_config.NumberColumn(min_value=0, max_value=100, step=1),
                "Special diet": st.column_config.NumberColumn(min_value=0, max_value=2000, step=5),
                "Rain": st.column_config.CheckboxColumn(help=f"{C.RAIN_THRESHOLD_MM:.0f} mm of rain or more"),
                "Temp °C": st.column_config.NumberColumn(min_value=15, max_value=40, step=0.5),
                "Campus event": st.column_config.CheckboxColumn(help="Sports day, visitors, programmes..."),
                "Public holiday": st.column_config.CheckboxColumn()})
    cond = cond.assign(plan_students=edited["Students on plan"].to_numpy(),
                       three_meal_share=edited["On 3-meal plan %"].to_numpy() / 100,
                       special_diet_students=edited["Special diet"].to_numpy(),
                       is_raining=edited["Rain"].to_numpy(), temperature_c=edited["Temp °C"].to_numpy(),
                       campus_event=edited["Campus event"].to_numpy(), public_holiday=edited["Public holiday"].to_numpy())

    plan = planner.plan(cond, tau)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Plates to cook", f"{plan['cook_total'].sum():,}",
              delta=f"{plan['expected_plates'].sum():,} expected to be eaten", delta_color="off", delta_arrow="off")
    m2.metric("Special diet plates", f"{plan['cook_special_diet'].sum():,}")
    busiest = plan.loc[plan["expected_plates"].idxmax()]
    m3.metric("Busiest meal", f"{busiest['expected_plates']:,} plates",
              delta=f"{busiest['date']:%a} {busiest['meal']}", delta_color="off", delta_arrow="off")
    if "peak_lines" in plan:
        m4.metric("Most serving lines needed", f"{int(plan['peak_lines'].max())}",
                  delta=f"{(plan['peak_lines'] >= C.SERVING_LINES['High']).sum()} meals at full staffing",
                  delta_color="off", delta_arrow="off")

    daily = plan.assign(day=plan["date"].dt.strftime("%a %d %b"))
    order = list(dict.fromkeys(daily["day"]))
    chart(alt.Chart(daily).mark_bar(stroke="#fcfcfb", strokeWidth=1.5).encode(
        x=alt.X("day:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("cook_total:Q", title="Plates to cook", stack="zero"),
        color=alt.Color("meal:N", scale=MEAL_COLORS, sort=C.MEALS, legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("meal_order:Q"),
        tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("meal:N", title="Meal"),
                 alt.Tooltip("cook_total:Q", format=",", title="Plates to cook"),
                 alt.Tooltip("expected_plates:Q", format=",", title="Expected eaten")]
    ).transform_calculate(meal_order="indexof(['breakfast','lunch','supper'], datum.meal)").properties(height=280))

    out = pd.DataFrame({
        "Day": plan["date"].dt.strftime("%a %d %b"), "Meal": plan["meal"].str.capitalize(),
        "Cook: main menu": plan["cook_main_menu"], "Cook: special diet": plan["cook_special_diet"],
        "Expected plates": plan["expected_plates"],
        "Likely range": plan["likely_low"].map("{:,}".format) + " – " + plan["likely_high"].map("{:,}".format)})
    if "peak_lines" in plan:
        out["Serving lines (peak)"] = plan["peak_lines"].astype(int)
        out["Busiest at"] = plan["busiest_slot"]
    out["Main menu"] = plan["main_dish"].map(lambda t: short_dish(t, 36))
    st.markdown("##### The plan")
    table(out, column_config={c: st.column_config.NumberColumn(format="localized")
                              for c in ["Expected plates", "Cook: main menu", "Cook: special diet"]})
    st.download_button("Download the plan (CSV)", plan.to_csv(index=False).encode("utf-8"),
                       file_name=f"kitchen_plan_{start}.csv", mime="text/csv")

    staffing = planner.staffing_for(cond)
    if staffing is not None:
        with st.expander("Serving lines for every 30 minutes"):
            s = staffing.assign(day=staffing["date"].dt.strftime("%a %d %b"),
                                part=staffing.groupby(["date", "meal"]).cumcount(),
                                cell=staffing["busy_level"] + " · " + staffing["serving_lines"].astype(str) + " lines")
            grid = s.pivot_table(index=["day", "meal"], columns="part", values="cell", aggfunc="first", sort=False)
            grid.columns = ["First 30 min", "Second 30 min", "Third 30 min", "Last 30 min"]
            table(grid.reset_index().rename(columns={"day": "Day", "meal": "Meal"}))
            st.caption(f"Assumed staffing: Low → {C.SERVING_LINES['Low']} lines, Medium → "
                       f"{C.SERVING_LINES['Medium']}, High → {C.SERVING_LINES['High']} "
                       f"(High = {C.HIGH_ARRIVALS:,}+ students arriving in 30 minutes).")


# ---------------------------------------------------------------------------
# Page: one meal
# ---------------------------------------------------------------------------
def page_meal(planner: KitchenPlanner, tau: float):
    st.title("Plan one meal")
    fc = get_forecast()
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        day = st.date_input("Date", value=date.today() + timedelta(days=1))
        meal = st.radio("Meal", C.MEALS, horizontal=True, format_func=lambda m: f"{m.capitalize()} ({C.MEAL_TIMES[m]})")
        d = planner.default_conditions([day], fc).iloc[0]
        st.caption(f"📅 {C.PHASE_LABELS[academic_phase(day)]} · weather: {d['weather_source']}")
        students = st.number_input("Students on a meal plan on campus", 0, 30000, int(d["plan_students"]), 50,
                                   key=f"stu-{day}")
        c1, c2 = st.columns(2)
        share = c1.slider("On the 3-meal plan (%)", 0, 100, int(round(d["three_meal_share"] * 100)), key=f"sh-{day}")
        special = c2.number_input("Special-diet students", 0, 2000, int(d["special_diet_students"]), 5, key=f"sd-{day}")
        rain = st.toggle("Rain expected (5 mm or more)", value=bool(d["is_raining"]), key=f"rain-{day}")
        event = st.toggle("Campus event", value=False, key=f"ev-{day}", help="Sports day, visitors, programmes...")
        holiday = st.toggle("Public holiday", value=bool(d["public_holiday"]), key=f"hol-{day}")
        temp = st.slider("Temperature (°C)", 18.0, 36.0, float(d["temperature_c"]), 0.5, key=f"t-{day}")

    base = pd.DataFrame([{"date": pd.Timestamp(day), "plan_students": students, "three_meal_share": share / 100,
                          "special_diet_students": special, "is_raining": rain, "temperature_c": temp,
                          "campus_event": event, "public_holiday": holiday, "weather_source": d["weather_source"]}])
    row = planner.plan(base, tau)
    r = row[row["meal"] == meal].iloc[0]

    with right:
        st.subheader(f"{meal.capitalize()} · {pd.Timestamp(day):%A %d %B %Y}")
        st.markdown(f"**Main menu:** {r['main_dish']}  \n**Special diet:** {r['special_diet_dish']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Expected", f"{r['expected_plates']:,}",
                  delta=f"{r['likely_low']:,}–{r['likely_high']:,}", delta_color="off", delta_arrow="off",
                  help="Expected plates. 8 out of 10 similar meals fell inside the range shown, "
                       "on weeks the model had not seen.")
        m2.metric("Cook (main)", f"{r['cook_main_menu']:,}", help="Main-menu plates to cook")
        m3.metric("Cook (special)", f"{r['cook_special_diet']:,}", help="Special-diet plates to cook")

        staffing = planner.staffing_for(base)
        if staffing is not None:
            s = staffing[staffing["meal"] == meal]
            st.markdown("##### Serving lines")
            chart(alt.Chart(s).mark_bar(cornerRadiusEnd=4, width={"band": 0.6}).encode(
                x=alt.X("slot:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("serving_lines:Q", title="Serving lines to open", scale=alt.Scale(domain=[0, 6])),
                color=alt.Color("busy_level:N", scale=LEVEL_COLORS, title="How busy",
                                legend=alt.Legend(orient="top")),
                tooltip=["slot:N", alt.Tooltip("busy_level:N", title="Busy level"),
                         alt.Tooltip("serving_lines:Q", title="Lines")]).properties(height=200))

        st.markdown("##### What would change it?")
        scenarios = {"This plan": base,
                     ("It stays dry" if rain else "It rains"): base.assign(is_raining=not rain),
                     ("No campus event" if event else "A campus event"): base.assign(campus_event=not event),
                     "10 % fewer students on campus": base.assign(plan_students=int(students * 0.9))}
        rows = []
        for name, cond in scenarios.items():
            x = planner.plan(cond, tau)
            x = x[x["meal"] == meal].iloc[0]
            rows.append({"Scenario": name, "Expected plates": x["expected_plates"],
                         "Change": x["expected_plates"] - r["expected_plates"], "Cook (total)": x["cook_total"]})
        table(pd.DataFrame(rows))
        st.markdown(
            f"> Based on the records so far, we expect about **{r['expected_plates']:,} plates**. Cooking "
            f"**{r['cook_main_menu']:,} main-menu plates** and **{r['cook_special_diet']:,} special-diet plates** "
            f"should fully serve students on about {r['tau_used']:.0%} of meals like this (chosen from the costs "
            f"in the sidebar). This should support, not replace, the catering manager's judgement.")


# ---------------------------------------------------------------------------
# Page: model performance
# ---------------------------------------------------------------------------
def page_performance(planner: KitchenPlanner):
    meta, rep = planner.meta, load_reports(planner.meta["trained_at"])
    pm = meta["plates_model"]
    st.title("Model performance")
    st.caption(f"Trained on {meta['source']} records {meta['history'][0]} → {meta['history'][1]}. "
               f"Every model was tuned with time-series cross-validation; the winner was chosen by its "
               f"cross-validation score and tested once on the last weeks ({meta['test_period'][0]} → "
               f"{meta['test_period'][1]}), which it had never seen.")
    hist_avg = meta["baseline_test_MAE"].get("Historical average")
    cook = rep["cook"]
    cur = cook[cook["plan"].str.startswith("Kitchen")]
    buf = cook[cook["plan"] == f"Forecast + buffer, tau = {min([0.5, 0.6, 0.7, 0.8, 0.9], key=lambda q: abs(q - meta['tau_default']))}"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Error (plates)", f"{pm['test']['MAE']:.0f}",
              delta=f"{pm['test']['WAPE %']:.1f} % WAPE", delta_color="off", delta_arrow="off",
              help="Average plates the forecast is off by on the test weeks (MAE), and as a % of plates (WAPE)")
    if hist_avg:
        m2.metric("vs baseline", f"{pm['test']['MAE'] / hist_avg - 1:+.0%}",
                  delta="error, vs historical avg", delta_color="off", delta_arrow="off",
                  help="Change in error compared with the historical-average baseline")
    if len(cur) and len(buf):
        m3.metric("Food waste", f"{buf.iloc[0]['plates wasted'] / cur.iloc[0]['plates wasted'] - 1:+.0%}",
                  delta=f"cost {buf.iloc[0]['cost (naira)'] / cur.iloc[0]['cost (naira)'] - 1:+.0%}",
                  delta_color="off", delta_arrow="off", help="Compared with the kitchen's current method")
    if meta["staffing"].get("available"):
        m4.metric("Staffing F1", f"{meta['staffing']['test_F1']:.2f}",
                  delta=meta["staffing"]["model"], delta_color="off", delta_arrow="off",
                  help="Macro F1 of the serving-line (busy level) classifier on the test weeks")

    st.subheader("1 · How many plates?")
    reg = rep["reg"]
    table(reg[["model", "CV MAE", "train MAE", "test MAE", "test RMSE", "test R2", "test WAPE %", "test bias"]],
          column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                         ["CV MAE", "train MAE", "test MAE", "test RMSE", "test WAPE %", "test bias"]}
          | {"test R2": st.column_config.NumberColumn(format="%.3f")})
    st.caption("MAE = average plates the forecast is off by. R² is high for every model because plate counts "
               "swing from hundreds in the breaks to thousands in term, so MAE and WAPE are the honest measures. "
               "A training MAE far below the test MAE means overfitting.")
    chart(hbar(reg, "model", "test MAE", "Test MAE (plates, lower is better)", highlight=pm["name"], fmt=".0f", sort="x"))

    st.markdown("##### Forecast vs reality on the test weeks")
    meal = st.radio("Meal", C.MEALS, horizontal=True, key="perf-meal")
    p = rep["pred"][rep["pred"]["meal"] == meal].copy()
    p["date"] = pd.to_datetime(p["date"])
    wide = p.rename(columns={C.TARGET: "Actual", "forecast": "Forecast", "plates_prepared": "Current method"})
    series = ["Actual", "Forecast"] + (["Current method"] if wide["Current method"].notna().any() else [])
    long = wide.melt(["date"], series, var_name="series", value_name="plates")
    hover = alt.selection_point(fields=["date"], nearest=True, on="mouseover", empty=False)
    color = alt.Color("series:N", scale=alt.Scale(domain=["Actual", "Forecast", "Current method"],
                                                  range=[BLUE, ORANGE, AQUA]), legend=alt.Legend(orient="top", title=None))
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(x=alt.X("date:T", title=None),
                                                            y=alt.Y("plates:Q", title="Plates"), color=color)
    dots = alt.Chart(long).mark_point(filled=True, size=50).encode(
        x="date:T", y="plates:Q", color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    rule = alt.Chart(wide).mark_rule(color=AXIS).encode(
        x="date:T", opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y")] + [alt.Tooltip(f"{s}:Q", format=",.0f") for s in series]
    ).add_params(hover)
    chart((lines + dots + rule).properties(height=300))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Error by meal**")
        table(rep["by_meal"].rename(columns={"Unnamed: 0": "meal"})[["meal", "MAE", "WAPE %", "bias"]].round(1))
    with c2:
        st.markdown("**Error by academic phase**")
        table(rep["by_phase"].rename(columns={"Unnamed: 0": "phase"})[["phase", "MAE", "WAPE %", "bias"]].round(1))

    st.markdown("##### What drives the forecast?")
    chart(hbar(rep["imp"].assign(**{"MAE increase": rep["imp"]["MAE increase"].clip(lower=0)}),
               "feature", "MAE increase", "Extra error when the feature is shuffled (plates)", fmt=".1f"))

    st.subheader("2 · How much to cook?")
    st.markdown(f"The kitchen cooks the forecast plus a buffer. The buffer comes from how wrong the model was on "
                f"weeks it had not seen. **τ** is the share of meals the plan should fully serve; the best τ is "
                f"shortage cost ÷ (shortage + waste cost) = **{meta['tau_default']:.2f}** with the default costs.")
    table(cook, column_config={c: st.column_config.NumberColumn(format="localized")
                               for c in ["plates wasted", "plates short", "cost (naira)"]})
    b = cook[cook["plan"].str.startswith("Forecast + buffer")].copy()
    b["tau"] = b["plan"].str.split("= ").str[1]
    pts = alt.Chart(b).mark_line(color=ORANGE, point=alt.OverlayMarkDef(size=60, color=ORANGE)).encode(
        x=alt.X("plates wasted:Q", title="Plates cooked but not eaten (test weeks)", scale=alt.Scale(zero=True)),
        y=alt.Y("plates short:Q", title="Plates short", scale=alt.Scale(zero=True)),
        tooltip=["plan:N", alt.Tooltip("plates wasted:Q", format=","), alt.Tooltip("plates short:Q", format=","),
                 alt.Tooltip("coverage %:Q", title="coverage %")])
    labels = alt.Chart(b).mark_text(align="left", dx=8, dy=-6, color=INK2).encode(
        x="plates wasted:Q", y="plates short:Q", text="tau:N")
    layers = pts + labels
    if len(cur):
        layers += alt.Chart(cur).mark_point(filled=True, size=120, color=AQUA).encode(
            x="plates wasted:Q", y="plates short:Q", tooltip=["plan:N", alt.Tooltip("plates wasted:Q", format=","),
                                                              alt.Tooltip("plates short:Q", format=",")])
    chart(layers.properties(height=300))
    st.caption("Orange: forecast + buffer at different τ. Aqua: the kitchen's current method. Points closer to "
               "the bottom-left are better. Coverage close to τ means the buffer is well calibrated.")

    if meta["staffing"].get("available"):
        st.subheader("3 · How many serving lines? (classification)")
        table(rep["clf"])
        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            cm = np.array(meta["staffing"]["confusion"])
            cells = pd.DataFrame([(a, p_, int(cm[i, j])) for i, a in enumerate(C.LEVELS)
                                  for j, p_ in enumerate(C.LEVELS)], columns=["actual", "predicted", "count"])
            base = alt.Chart(cells).encode(x=alt.X("predicted:N", sort=C.LEVELS, title="Predicted"),
                                           y=alt.Y("actual:N", sort=C.LEVELS, title="Actual"),
                                           tooltip=["actual:N", "predicted:N", alt.Tooltip("count:Q", format=",")])
            chart((base.mark_rect(cornerRadius=4).encode(color=alt.Color(
                "count:Q", scale=alt.Scale(range=["#eef4fd", "#104281"]), legend=None))
                + base.mark_text(fontSize=14).encode(text=alt.Text("count:Q", format=","), color=alt.condition(
                    alt.datum.count > float(cm.max()) * 0.55, alt.value("white"), alt.value("#0b0b0b")))
            ).properties(height=250))
        with c2:
            rpt = meta["staffing"]["report"]
            table(pd.DataFrame([{"Level": lv, "Precision": rpt[lv]["precision"], "Recall": rpt[lv]["recall"],
                                 "F1": rpt[lv]["f1-score"], "Slots": int(rpt[lv]["support"])} for lv in C.LEVELS]).round(2))
            st.markdown("- **Missed a High slot** (false negative): too few lines open and long queues. This is "
                        "the costly mistake, so **recall on High** matters most.\n"
                        "- **False alarm for High** (false positive): extra staff on a normal slot. Costs "
                        "wages but harms no one.")


# ---------------------------------------------------------------------------
# Page: data
# ---------------------------------------------------------------------------
def page_data(planner: KitchenPlanner):
    st.title("Data & real records")
    tab0, tab1, tab2, tab3 = st.tabs(["Student survey", "Explore", "Data quality", "Upload real records"])
    with tab0:
        page_survey()
    df = planner.history
    with tab1:
        st.caption(f"{len(df):,} meals, {df.date.min():%b %Y} → {df.date.max():%b %Y} ({planner.meta['source']} "
                   "records). Weather is real (Open-Meteo, Ilishan-Remo); meal counts are simulated until real "
                   "records are uploaded.")
        lec = df[df["academic_phase"] == "lectures"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Turnout in lecture weeks (% of students on a plan)**")
            t = lec.groupby(["day_of_week", "meal"], as_index=False)["turnout_rate"].mean()
            chart(alt.Chart(t).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=50)).encode(
                x=alt.X("day_of_week:N", sort=C.DAYS, title=None,
                        axis=alt.Axis(labelExpr="slice(datum.label, 0, 3)", labelAngle=0)),
                y=alt.Y("turnout_rate:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("meal:N", scale=MEAL_COLORS, legend=alt.Legend(orient="top", title=None)),
                tooltip=["day_of_week:N", "meal:N", alt.Tooltip("turnout_rate:Q", format=".0%")]).properties(height=260))
        with c2:
            st.markdown("**Average plates per meal by academic phase**")
            ph = df.groupby("academic_phase", as_index=False)[C.TARGET].mean()
            ph["phase"] = ph["academic_phase"].map(C.PHASE_LABELS)
            chart(hbar(ph, "phase", C.TARGET, "Plates per meal"))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Rain and turnout (term time)**")
            term = df[df["academic_phase"].isin(["lectures", "exams"])].dropna(subset=["is_raining"])
            rn = term.assign(weather=np.where(term["is_raining"] == 1, "Rainy day", "Dry day")).groupby(
                ["meal", "weather"], as_index=False)["turnout_rate"].mean()
            chart(alt.Chart(rn).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("meal:N", sort=C.MEALS, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("weather:N", sort=["Dry day", "Rainy day"]),
                y=alt.Y("turnout_rate:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("weather:N", scale=alt.Scale(domain=["Dry day", "Rainy day"], range=[GREY, BLUE]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["meal:N", "weather:N", alt.Tooltip("turnout_rate:Q", format=".1%")]).properties(height=260))
        with c2:
            st.markdown("**Plates per day**")
            daily = df.groupby("date", as_index=False)[C.TARGET].sum()
            band = alt.Chart(pd.DataFrame({"s": [pd.Timestamp(planner.meta["test_period"][0])],
                                           "e": [df["date"].max()]})).mark_rect(color="#f0efec").encode(x="s:T", x2="e:T")
            line = alt.Chart(daily).mark_line(strokeWidth=1, color=BLUE).encode(
                x=alt.X("date:T", title=None), y=alt.Y(f"{C.TARGET}:Q", title=None),
                tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y"), alt.Tooltip(f"{C.TARGET}:Q", format=",")])
            chart((band + line).properties(height=260))
            st.caption("Shaded: the test weeks. Dips are the mid-year break and long vacation.")

    with tab2:
        a = load_reports(planner.meta["trained_at"])["audit"]
        if a:
            c1, c2 = st.columns(2)
            c1.markdown("**Problems found in the raw log**")
            c1.write({k: v for k, v in a["audit"].items() if k != "missing_values"} |
                     {"missing values per column": a["audit"].get("missing_values")})
            c2.markdown("**What the cleaning step did**")
            c2.write(a["cleaning"])
        st.markdown("Missing feature values (temperature, rain) are filled inside the model pipeline with "
                    "training-data medians or most common values. Rows with a missing or impossible plate count are "
                    "dropped: a guessed target would teach the model our guess.")

    with tab3:
        page_upload(planner)


def page_survey():
    if not C.SURVEY_PATH.exists():
        st.info("No survey responses yet (data/survey/survey_responses.csv).")
        return
    from src import survey as SV
    from src.simulate import PRIOR
    s = SV.load()
    on = s[s["plan"].isin(["3 meals a day", "2 meals a day"])]
    two = on[on["plan"] == "2 meals a day"]
    st.caption(f"{len(s)} anonymous answers from Babcock students (Google Form). They replace the guessed "
               "behaviour behind the simulated meal log; each estimate is blended with the earlier guess, "
               f"which counts as {SV.PRIOR_WEIGHT} answers.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Responses", f"{len(s)}")
    m2.metric("On the 2-meal plan", f"{(on['plan'] == '2 meals a day').mean():.0%}")
    m3.metric("Lunches eaten (2-meal plan)", f"{two['days_lunch'].mean() / 7:.0%}",
              help="Average days a week they eat lunch at the cafeteria, out of 7")
    m4.metric("Eat less in exam weeks", f"{(on['exam'].dropna() == 'Less often').mean():.0%}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Days a week students eat each meal at the cafeteria (of 7)**")
        d = pd.DataFrame({"meal": C.MEALS, "days": [on[f"days_{m}"].mean() for m in C.MEALS]})
        chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4, width={"band": 0.55}).encode(
            x=alt.X("meal:N", sort=C.MEALS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("days:Q", title=None, scale=alt.Scale(domain=[0, 7])),
            color=alt.Color("meal:N", scale=MEAL_COLORS, legend=None),
            tooltip=["meal:N", alt.Tooltip("days:Q", format=".1f")]).properties(height=240))
    with c2:
        st.markdown("**Which meals students eat on weekends**")
        wk = pd.DataFrame([{"day": day.capitalize(), "meal": m,
                            "share": on[day].dropna().astype(str).str.contains(m.capitalize()).mean()}
                           for day in ("saturday", "sunday") for m in C.MEALS])
        chart(alt.Chart(wk).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("day:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("meal:N", sort=C.MEALS),
            y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("meal:N", scale=MEAL_COLORS, legend=alt.Legend(orient="top", title=None)),
            tooltip=["day:N", "meal:N", alt.Tooltip("share:Q", format=".0%")]).properties(height=240))
    if C.CALIBRATION_PATH.exists():
        cal = json.loads(C.CALIBRATION_PATH.read_text())
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Dish appeal (average rating × share who eat it)**")
            ds = pd.DataFrame({"dish": list(cal["dish_scores"]), "score": list(cal["dish_scores"].values())})
            chart(hbar(ds, "dish", "score", "Appeal score", fmt=".2f"))
        with c2:
            st.markdown("**What the survey changed in the model**")
            table(pd.DataFrame({
                "Assumption": ["On the 3-meal plan", "2-meal turnout: breakfast", "2-meal turnout: lunch",
                               "2-meal turnout: supper", "Saturday lunch effect", "Sunday supper effect",
                               "Exam-week effect", "Rain effect"],
                "First guess": [PRIOR["three_meal_share"], PRIOR["r2"]["breakfast"], PRIOR["r2"]["lunch"],
                                PRIOR["r2"]["supper"], PRIOR["day_effect"].get("lunch|5", 1.0),
                                PRIOR["day_effect"].get("supper|6", 1.0), 1.0, PRIOR["rain_effect"]],
                "Used (survey blended)": [cal["three_meal_share"], cal["r2"]["breakfast"], cal["r2"]["lunch"],
                                          cal["r2"]["supper"], cal["day_effect"]["lunch|5"],
                                          cal["day_effect"]["supper|6"], cal["exam_effect"], cal["rain_effect"]]}
            ).round(2))
    st.caption("Caveat: 46 answers, collected mostly through our own class networks, may not represent every "
               "department. Percentages carry a margin of error of roughly ±14 points.")


def page_upload(planner: KitchenPlanner):
    st.markdown("If Catering & Food Services shares real meal counts, put them in the layout of "
                "`forms/TEMPLATE_kitchen_records_SIMULATED.csv` (one row per meal) and upload the CSV here. "
                "The app checks its forecasts against them and can retrain on them.")
    file = st.file_uploader("Responses CSV", type="csv")
    c1, c2 = st.columns([2, 1])
    estimate = c1.checkbox("Use the calendar estimate of students on a meal plan for each week (recommended)",
                           value=True, help="Head-counts differ a lot between term and breaks.")
    fmt = c2.selectbox("Date format in the file", ["DD/MM/YYYY", "MM/DD/YYYY"],
                       help="Nigerian spreadsheets normally use DD/MM/YYYY")
    students = share = special = None
    if not estimate:
        c1, c2, c3 = st.columns(3)
        students = c1.number_input("Students on a meal plan (every week)", 100, 30000, 8000, 50)
        share = c2.number_input("On the 3-meal plan (%)", 0, 100, 60) / 100
        special = c3.number_input("Special-diet students", 0, 2000, 180, 5)
    if file is None:
        st.info("No file yet. Any number of meals can be uploaded to check the forecasts, "
                f"but retraining needs at least {C.MIN_REAL_WEEKS} weeks of records.")
        return
    from src.data_prep import build_table, from_google_form
    try:
        log, slots = from_google_form(pd.read_csv(file), students, share, special,
                                      "%d/%m/%Y" if fmt == "DD/MM/YYYY" else "%m/%d/%Y")
        table_, clean_log = build_table(log)
    except Exception as exc:  # show the problem instead of crashing
        st.error(f"Could not read this file: {exc}")
        return
    weeks = (table_["date"].max() - table_["date"].min()).days // 7 if len(table_) else 0
    st.success(f"{len(table_)} meals read ({table_['date'].min():%d %b %Y} → {table_['date'].max():%d %b %Y}, "
               f"{weeks} weeks) · cleaning: {clean_log}")
    if len(table_):
        pred = planner.plates_model.predict(table_[C.FEATURES])
        err = pred - table_[C.TARGET]
        c1, c2, c3 = st.columns(3)
        c1.metric("Model error on these real meals (MAE)", f"{np.abs(err).mean():.0f} plates")
        c2.metric("As % of plates (WAPE)", f"{100 * np.abs(err).sum() / table_[C.TARGET].sum():.1f} %")
        c3.metric("Bias", f"{err.mean():+.0f} plates", help="Positive = the model over-forecasts")
        table(table_[["date", "meal", C.TARGET, "special_diet_served"]].assign(forecast=pred.round()))
    if st.button("Save these records to the project", type="primary"):
        C.REAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        old = pd.read_csv(C.REAL_LOG_PATH, parse_dates=["date"]) if C.REAL_LOG_PATH.exists() else pd.DataFrame()
        merged = pd.concat([old, log]).drop_duplicates(["date", "meal"], keep="last").sort_values(["date", "meal"])
        merged.to_csv(C.REAL_LOG_PATH, index=False)
        if len(slots):
            olds = pd.read_csv(C.REAL_SLOT_PATH) if C.REAL_SLOT_PATH.exists() else pd.DataFrame()
            pd.concat([olds, slots]).drop_duplicates(["date", "meal", "slot"], keep="last").to_csv(C.REAL_SLOT_PATH, index=False)
        st.success(f"Saved. {len(merged)} real meals stored in data/real/.")
    real_weeks = 0
    if C.REAL_LOG_PATH.exists():
        rl = pd.read_csv(C.REAL_LOG_PATH, parse_dates=["date"])
        real_weeks = (rl["date"].max() - rl["date"].min()).days // 7
    if st.button(f"Retrain on real records ({real_weeks} weeks stored)", disabled=real_weeks < C.MIN_REAL_WEEKS,
                 help=f"Needs at least {C.MIN_REAL_WEEKS} weeks of real records"):
        from src import train
        with st.spinner("Retraining on real records..."):
            train.main("real", verbose=False)
        st.cache_resource.clear(); st.cache_data.clear(); st.rerun()


# ---------------------------------------------------------------------------
# Page: about
# ---------------------------------------------------------------------------
def page_about(planner: KitchenPlanner):
    meta = planner.meta
    st.title("About this system")
    st.markdown(f"""
**Problem.** Babcock's cafeteria cooks for thousands of students three times a day. Cook too much and food is
thrown away; cook too little and students go unserved and queues grow. This system forecasts each meal and turns
the forecast into a cooking and staffing plan.

**What it decides, for every meal**

| Decision | How |
|---|---|
| How many plates will be eaten? | **{meta['plates_model']['name']}** regression predicting the *turnout rate* (plates ÷ students on a meal plan) × students on campus |
| How many to cook? | the forecast + a buffer learned from the model's errors on unseen weeks, at τ = shortage cost ÷ (shortage + waste cost) |
| Special diet | dietician-approved list × average special-diet turnout for that meal and phase |
| How many serving lines? | **{meta['staffing'].get('model', '-')}** classifier: busy level (Low / Medium / High) for each 30 minutes |

**What is real and what is simulated**

| Real | Simulated (until real records arrive) |
|---|---|
| **Survey of {meta.get('survey_responses') or 0} Babcock students**: plan types, how often they eat each meal, weekend, exam and rain effects, arrival times, dish ratings | total number of students on meal plans |
| BUSA weekly menu (main + special diet), meal times, calendar structure, Sabbath, vespers, public holidays | plates served and arrivals per 30 minutes (generated from the survey's behaviour) |
| **Daily weather in Ilishan-Remo** since 2022 (Open-Meteo) and the live forecast | |

A short **student survey** (one Google Form) collects real meal habits to replace the simulation's assumptions.
If Catering shares real meal counts, they can be uploaded on the *Data & real records* page; with
{C.MIN_REAL_WEEKS}+ weeks the models can be retrained on real data only.

**Method (BU-CSC 325).** Cleaning a messy log, feature engineering with leakage-safe lag features, a
`ColumnTransformer` + `Pipeline`, baselines, Linear / Ridge / Decision Tree / Random Forest / Gradient Boosting
regressors and Logistic Regression / KNN / Decision Tree / SVM classifiers tuned with `GridSearchCV` and
`TimeSeriesSplit`, models chosen by cross-validation, and a single honest test on the latest weeks.

**Limitations.** The meal counts are simulated, so real accuracy is unknown until real records are used.
If a dish runs out, the count shows plates available rather than plates wanted (record when food ran out). With a weekly
menu that never changes, the data cannot tell which dishes students prefer. Staffing levels per busy level are
assumptions.

**Responsible use.** Only aggregate counts are used, never individual students. The plan supports, and does
not replace, the catering manager's judgement.
""")


# ---------------------------------------------------------------------------
PAGES = {"Weekly plan": page_week, "Plan one meal": page_meal, "Model performance": page_performance,
         "Data & real records": page_data, "About": page_about}


def main():
    planner = get_planner()
    with st.sidebar:
        st.markdown("### 🍲 Babcock Cafeteria Planner")
        choice = st.radio("Go to", list(PAGES), label_visibility="collapsed")
        st.divider()
        st.markdown("**Cost of a mistake** (₦ per plate)")
        waste = st.number_input("Plate cooked but not eaten", 50, 10000, C.WASTE_COST, 50)
        short = st.number_input("Student left unserved", 50, 10000, C.SHORTAGE_COST, 50)
        tau = tau_from_costs(waste, short)
        st.caption(f"→ cook enough to fully serve about **{tau:.0%}** of meals (τ = {tau:.2f})")
        st.divider()
        pm = planner.meta["plates_model"]
        st.caption(f"Plates model: **{pm['name']}** · error ≈ {pm['test']['MAE']:.0f} plates "
                   f"({pm['test']['WAPE %']:.1f} %)")
        if planner.meta["staffing"].get("available"):
            st.caption(f"Staffing model: **{planner.meta['staffing']['model']}** · "
                       f"F1 {planner.meta['staffing']['test_F1']:.2f}")
        if planner.meta["source"] == "simulated":
            n = planner.meta.get("survey_responses")
            st.caption(f"⚠️ Meal counts are simulated from {'a survey of ' + str(n) + ' students' if n else 'assumptions'}"
                       " and real Ilishan-Remo weather.")
        st.caption("BU-CSC 325 · Introduction to Machine Learning")
    page = PAGES[choice]
    if page in (page_week, page_meal):
        page(planner, tau)
    else:
        page(planner)


main()
