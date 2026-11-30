# Model design: what to predict, what to train on, and how

*Research brief for the BU-CSC 325 campus meal demand project · November 2026*

> **Update (25 Nov 2026):** the group chose a **campus-only** system. The student-facing app features are dropped,
> and the 30-minute busy-level model (layer 3) is now used for **serving-line staffing**. The cook quantity uses the
> winning model's forecast plus an error buffer, because it was better calibrated than gradient-boosting quantiles on the
> latest data. The simulation now uses **real Ilishan-Remo weather** from Open-Meteo.

This document explains how our model should work, what data it must learn from, and why. It is
based on published studies of university canteen forecasting, Babcock's own food-services pages,
and the BUSA weekly meal plan. Sources are listed at the end.

---

## 1. The short version

1. **Predict turnout, not just plates.** Babcock students prepay for a 2-meal or 3-meal plan and
   cannot cook in the halls, so almost every boarder eats at the cafeteria. The real question is
   *"of the students entitled to this meal, how many will turn up?"* Model the **turnout rate**,
   then multiply by the number of eligible students. Rates stay stable across semesters even when
   enrolment changes; raw counts do not.
2. **Forecast in layers.** (a) total plates per meal, (b) how those plates split between the menu
   options and the special diet, (c) arrivals per 30-minute slot. Layer (a) is the core model;
   (b) and (c) power the kitchen plan and the student app.
3. **"How much to cook" is a separate decision from "how many will come".** Cook the forecast
   *quantile* set by the cost of waste versus the cost of a shortage (the "newsvendor" rule).
4. **The best published models are boosted trees** trained on calendar features, yesterday's /
   last week's counts, weather and events. Beat a "same meal last week" baseline first.
5. **Data is the bottleneck, not algorithms.** Babcock's site says nothing about attendance being
   recorded. Our first job is to get real counts from Catering & Food Services, or start
   collecting them, and to run a student survey.
6. **The student side is also a data source.** Meal ratings, optional "I'm skipping this meal"
   taps, and busy-time reports all improve the forecast. However, research shows pre-commitments are not
   the same as attendance, so treat them as features, not as the truth.

---

## 2. What we know about Babcock's cafeteria

| Fact | Where it comes from | What it means for the model |
|---|---|---|
| One cafeteria ("BU Cafeteria") described on the website | babcock.edu.ng food services | Model meals, not many sites. Check with the group whether there are other serving points. |
| Students pay for **2 or 3 meals a day** per semester (prepaid) | food services page; 2026/27 fees report | Demand = eligible students × turnout. 2-meal students skip one meal, usually breakfast. |
| On-campus students may not cook in halls | Babcock University Medical Journal study | Turnout is high and stable during term, and collapses during breaks. |
| Breakfast 8–10, lunch 12–2, supper 5–7, every day | cafe-hours page | Fixed 2-hour windows, so 30-minute slots work well for crowd forecasts. |
| Lacto-ovo vegetarian menu | food services page; BUSA menu | Dish categories: rice, beans, swallow, yam, pasta, bread/cereal. No meat. |
| **Fixed weekly rotation**: the same dishes every Monday lunch, and so on | BUSA weekly meal plan | Menu and weekday are *the same information*. See section 5.3. |
| Each meal has a **Main Menu** and a **Special Diet** line | BUSA weekly meal plan | Forecast the special-diet count separately: a small, near-fixed group. |
| Special diet needs a written request certified by the University Dietician | food services page | The special-diet population is a known list, which makes it easy to predict. |
| Saturday lunch is a special Sabbath meal (jollof, cake, zobo) | BUSA weekly meal plan | Add Sabbath and Friday-vespers flags; Saturday behaves differently. |
| ~13,000 students in total | food services page footer | University-wide figure. We need the number *on meal plans* each semester. |

---

## 3. One system, two sides

```
                    ┌──────────────── DATA ────────────────┐
  Kitchen records   │ plates served per meal (+ per option) │
  (scans / tallies) │ leftovers, sold-out time              │
  Registry          │ students on 2-meal / 3-meal / special │
  Calendar          │ semester, exams, breaks, Sabbath      │
  Weather API       │ rain, temperature                     │
  Student app       │ ratings, "skipping" taps, busy reports│
                    └──────────────────┬────────────────────┘
                                       ▼
                     ┌──────── FORECASTING MODELS ────────┐
                     │ 1. turnout / plates per meal        │
                     │ 2. split by menu option + diet      │
                     │ 3. arrivals per 30-min slot         │
                     └───────┬──────────────────┬─────────┘
                             ▼                  ▼
   CAMPUS (kitchen) SIDE                 STUDENT SIDE
   • plates to cook per option           • today's menu + special diet
     (quantile / service level)          • "best time to go": busy level
   • staff per serving window              per 30-min slot (Low/Med/High)
   • weekly plan + ingredient totals     • rate the meal (feeds the model)
   • waste vs forecast dashboard         • optional "I'll skip lunch" tap
```

Universities already run student-facing crowd tools. UMass students trained Prophet on dining
occupancy data, UNH built an activity meter from 15-minute entry counts, and Vanderbilt and Wisconsin use
commercial occupancy sensors that also predict the next hour. Every one of these projects reports
the same main obstacle: **getting access to the data**.

---

## 4. What exactly the model predicts

| Layer | Target (y) | One row = | ML task | Who uses it |
|---|---|---|---|---|
| **1 · Core** | `turnout_rate` = plates served ÷ eligible students (convert back to plates) | date × meal | Regression | Kitchen |
| 1b · Decision | plates to cook = demand quantile τ | date × meal | Quantile regression | Kitchen |
| 2 · Split | share of plates per menu option; special-diet count | date × meal × option | Regression (shares) | Kitchen |
| 3 · Crowd | arrivals per 30-min slot, or busy level Low/Med/High | date × meal × slot | Regression / **classification** | Students + staffing |

Layer 3's busy level is a natural home for the course's **classification** requirement:
"How busy will the cafeteria be at 12:30?" is a question students actually ask. The TU Dresden canteen study
forecasts both dish shares and absolute portions, which is the layer 1 + layer 2 design above.

**How much to cook (newsvendor rule).** If a wasted plate costs `co` and a student left unserved
costs `cu`, the best quantity is the demand quantile τ = cu / (cu + co). Example: ₦700 per wasted
plate and ₦1,000 per plate short gives τ ≈ 0.59, so we cook the 59th-percentile forecast. Two equivalent
ways to get it:
- predict the mean, then add a buffer from past errors (what our code does now), or
- train a quantile model directly: `HistGradientBoostingRegressor(loss="quantile", quantile=τ)`
  (verified working in our installed scikit-learn 1.9).

---

## 5. What to train it on

### 5.1 Data to collect

| Data | Columns | Source | Known before the meal? |
|---|---|---|---|
| **Plates served (target)** | date, meal, option, count, ideally timestamps | ID/ticket scans, a tally counter at the serving line, or production sheets (prepared − leftover) | No (it is the target) |
| Leftovers / waste | plates or kg left per option | kitchen | No: **evaluation only, never a feature** |
| Sold out? | option, time it ran out | kitchen | No: used to correct censored demand |
| Eligible students | count on 2-meal plan, 3-meal plan, special diet, per semester | registry / bursary / dietician | Yes |
| Academic calendar | semester start/end, exams, breaks, week of semester | academic calendar PDF | Yes |
| Campus & religious schedule | Friday vespers, Sabbath services, Week of Prayer, sports, matriculation, convocation, parents' visits | chaplaincy, student affairs | Yes |
| Menu | options per meal (BUSA weekly plan), dish categories, number of options | BUSA / Catering | Yes |
| Weather | daily rain, temperature for Ilishan-Remo | Open-Meteo archive (free) + forecast | Yes (forecast) |
| Public holidays | date | calendar | Yes |
| Student feedback | dish ratings, "skip" taps, busy reports | student app / form | Partly (only past ratings) |

**Watch out for censored demand.** When a dish sells out, the count records how many plates were *available*, not how many students
*wanted* one. Forecasting from raw sales therefore under-estimates busy meals, as the stock-out literature shows. Record
sold-out times; then either drop those rows from training or mark them with a `sold_out` flag.

### 5.2 How much data

- Weekday and meal patterns need **at least 6–8 weeks** of term-time data.
- Breaks, exams and the start/end of semester only repeat once or twice a year, so the model needs
  **a full session or more** to learn them. Until then, give it the head-count (`eligible students`)
  and phase flags so it does not have to learn breaks from scratch.
- Published canteen studies used one to three years of daily data.

### 5.3 Features (all must be known before the meal)

| Group | Features | Why |
|---|---|---|
| Calendar | meal period, day of week, week of semester, academic phase, days to exams, public holiday | strongest structure in every study |
| SDA campus | `is_sabbath`, `friday_vespers`, `week_of_prayer`, special Sabbath lunch | Babcock-specific; Saturday behaves differently |
| Population | eligible students by plan type, special-diet list size | turns counts into rates; handles enrolment changes |
| **Lags** | same meal 1 week ago, same meal yesterday, 4-week average of the same weekday-meal, last week's turnout rate | the previous day's count was among the most influential features in a university restaurant study |
| Menu | dish categories, number of options, popular-dish flag, `menu_changed` | only useful once the rotation changes (see below) |
| Weather | rain, temperature | rain changes whether students walk to the cafeteria |
| Feedback | last rating of this dish, number of "skip" taps | the student side improves the kitchen side |

**The fixed-rotation trap.** Because every Monday lunch has the same menu, the model cannot tell
whether Monday lunch is busy *because of the dish* or *because it is Monday*. The two are perfectly
confounded, just like the price/special-menu issue we already found. So:
- while the rotation never changes, `day_of_week × meal` already contains all the menu information;
- dish effects become learnable only when menus change (new semester, swapped dish) or through
  student ratings and surveys;
- the option **split** (layer 2) is still learnable, because options within one meal compete with each other.

**Lags and the forecast horizon.** A lag is only legal if it is known at prediction time. If the
kitchen plans **next week's** shopping, only lags of 7 days or more can be used. For
**tomorrow's** cooking, yesterday's count is allowed. Decide the horizon first; we suggest
building a weekly model (lags ≥ 7) and, optionally, a next-day model (lag 1).

---

## 6. Models: what to try, in order

| Step | Model | Purpose |
|---|---|---|
| 0 | **Seasonal naive**: same meal last week | the bar any model must clear |
| 0 | Historical average (weekday × meal × phase) | our current baseline |
| 1 | Linear / Ridge on the turnout rate | interpretable; coefficients explain effects (Week 3) |
| 2 | Decision tree, Random Forest | course models; handle interactions |
| 3 | **Gradient boosting** (`HistGradientBoostingRegressor`) | what the literature uses most: boosted trees won the university refectory study (R = 0.96) and were top performers in campus-dining and restaurant studies |
| 4 | Quantile gradient boosting at τ | the cook quantity directly |
| 5 | Classifier for busy level per slot (LogReg, KNN, Tree, SVM) | the student-side feature and the course classification requirement |

Prophet/SARIMA are optional comparisons. They suit a single long series, but they handle
features (menus, head-counts) less naturally than tree models.

**Be suspicious of perfect scores.** One 2025 campus-dining study reports R² = 0.999 for Lasso.
Our Week 2 slides list "unexpected high score → check for leakage" as a common error. A score that
high on real canteen data usually means the target leaked into the features, so we should say this in the report.

---

## 7. How to evaluate it honestly

- **Time-based validation only**: rolling-origin (`TimeSeriesSplit`) for tuning, and the last few weeks
  as an untouched test set. Never a random split.
- **Metrics**
  - **MAE** in plates (what the kitchen understands)
  - **WAPE** = Σ|error| / Σ actual, a percentage that compares breakfast with lunch fairly
  - **Bias** = mean(forecast − actual), to show whether we systematically over- or under-cook
  - **Pinball loss** and **coverage** for the quantile model (does the 80 % quantile cover ~80 % of meals?)
  - **Decision value**: plates wasted, plates short and ₦ cost versus the kitchen's current method
- Report results **per meal period and per phase**, because a model can look good on average and fail on Sabbath
  lunch or on the first day of a break.

---

## 8. Getting real data: a practical plan

1. **Ask Catering & Food Services (this week).** Kitchens usually keep production sheets: plates
   prepared, leftovers and stock issued. Even 2–3 months of these sheets give a real target. Also ask how many
   students are on 2-meal and 3-meal plans, and how many are on special diets.
2. **If no records exist, start counting now.**
   - A Google Form for kitchen staff to fill in after each meal: date, meal, options served, plates prepared,
     plates left, time any dish ran out.
   - A hand tally counter (or volunteers) at the serving line, counting in 30-minute slots. This gives
     layer 3 data.
3. **Run a student survey (Google Form, ~5 minutes):** plan type, which meals you usually attend, how often you skip
   on Sabbath, exam weeks and rainy days, and a 1–5 rating of each BUSA menu dish. Use the answers to
   **calibrate our simulator** so the synthetic data reflects real habits until real counts accumulate.
4. **Weather:** download Ilishan-Remo daily rain and temperature from the Open-Meteo archive.
5. **Be transparent in the report:** "trained on survey-calibrated simulated data, validated on N weeks
   of real counts" is honest and defensible.

---

## 9. How this changes our current code

| Now | Recommended |
|---|---|
| 3 fictional cafeterias | Babcock's cafeteria, modelled by meal and option (confirm with the group whether there are other serving points) |
| invented dishes | the real BUSA weekly rotation: main menu options + special diet |
| target = plates served | target = turnout rate × eligible students (2-meal / 3-meal plans) |
| no lag features | same-meal lag-7, 4-week rolling mean (lag-1 for a next-day model) |
| RF best model | add `HistGradientBoostingRegressor` + a quantile version for cook quantity |
| demand level per meal (classification) | busy level per 30-min slot for the student app |
| simulated data only | survey-calibrated simulation now; real counts as soon as they exist |

---

## Sources

- Turker (2025). Reducing Food Waste in Campus Dining: A Data-Driven Approach to Demand Prediction. *Sustainability* 17(2):379. https://mdpi.com/2071-1050/17/2/379
- Aci & Yergök (2023). Demand forecasting for a university refectory (calendar effects, meal ingredients). https://hrcak.srce.hr/en/309217
- Pereira (2018). Going zero waste in canteens: exploring food demand with data analytics (University of Porto). https://repositorio-aberto.up.pt/handle/10216/114088
- Woltmann, Drechsel, Hartmann & Lehner (2022). Ingredient-based Forecast of Sold Dish Portions in Campus Canteen Kitchens. ICDEW. https://fis.tu-dresden.de/portal/en/publications/ingredientbased-forecast-of-sold-dish-portions-in-campus-canteen-kitchens(6f2d5d12-3358-48a8-91ba-89029172b343).html
- Food portions sales in a canteen context (TU Dresden dataset). https://ieee-dataport.org/documents/food-portions-sales-canteen-context
- Forecasting daily customer flow in restaurants: a multifactor machine learning approach (2025). https://journal.hep.com.cn/aci/EN/10.3934/aci.2025011
- A Bayesian approach for predicting food and beverage sales in staff canteens and restaurants. https://arxiv.org/pdf/2005.12647
- Pre-ordering in a university canteen and uncollected orders (2021). https://pmc.ncbi.nlm.nih.gov/articles/PMC8000212
- Ban & Rudin (2019). The Big Data Newsvendor: Practical Insights from Machine Learning. *Operations Research* 67(1).
- Oroojlooyjadid, Snyder & Takáč. Applying Deep Learning to the Newsvendor Problem. https://www.arxiv.org/pdf/1607.02177 ; critical-ratio quantile note (Lancaster): https://eprints.lancs.ac.uk/158313/1/newsvendor.pdf
- FreshRetailNet-50K: stockout-annotated censored demand dataset. https://arxiv.org/pdf/2505.16319
- Footfall for finer food forecasts (Cardiff). https://orca.cardiff.ac.uk/101441/1/Footfall%20for%20finer%20food%20forecasts%20pre-print.pdf
- scikit-learn: prediction intervals for gradient boosting (quantile loss). https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html
- Crowd tools: UMass "Beat the Crowd" https://github.com/ApurvShah007/beat-the-crowd-umass-model ; UNH activity meter https://posters.unh.edu/private_media/8490/ ; Vanderbilt occupancy monitoring https://news.vanderbilt.edu/2022/09/08/campus-dining-libraries-launch-new-capacity-monitoring-system-to-improve-student-experience
- Babcock Catering & Food Services: https://babcock.edu.ng/food-services ; dining hours: https://babcock.edu.ng/food-services/cafe-hours ; legacy page: https://legacy.babcock.edu.ng/student-life/food-services
- 2026/27 feeding fees (news report): https://www.legit.ng/people/1730670-babcock-university-20262027-amount-students-pay-feeding-accommodation/
- Students' reliance on the cafeteria (BUMJ): https://bumj.babcock.edu.ng/index.php/bumj/article/view/665
- Open-Meteo historical weather API: https://open-meteo.com/en/docs/historical-weather-api
- QR food-card system at a Nigerian university (FoodCardQR): https://fjs.fudutsinma.edu.ng/index.php/fjs/article/view/4341
- Prognolite restaurant POS sample (Open Food Hackdays): https://github.com/foodopendata/prognolite-sample
