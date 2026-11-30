# Babcock Cafeteria Planner

**BU-CSC 325 Introduction to Machine Learning · group project**

A machine-learning planning system for the **campus kitchen**. For every breakfast, lunch and supper it answers:

| Question | ML task | Model (chosen by cross-validation) |
|---|---|---|
| How many plates will be eaten? | Regression on the **turnout rate** (plates ÷ students on a meal plan) | Gradient Boosting (Random Forest close behind), compared with 2 baselines, Linear, Ridge, Decision Tree |
| How many plates should we cook? | Newsvendor decision | forecast + a buffer learned from the model's errors on unseen weeks |
| How many serving lines to open? | Classification of each 30-minute slot (Low / Medium / High) | Logistic Regression, compared with KNN, Decision Tree, SVM |

The lecturer asked for **both a notebook and an app**:

- **Notebook:** [`notebooks/babcock_meal_demand_colab.ipynb`](notebooks/babcock_meal_demand_colab.ipynb). It is
  self-contained and opens in Google Colab (File → Upload notebook → Runtime → Run all, about 2–5 minutes). Tested on
  pandas 3.1 / scikit-learn 1.9 and Colab-era pandas 2.2 / scikit-learn 1.6.
- **App:** `streamlit run app.py`. It uses the same method, packaged as a tool for the catering manager.
- **Website (hosted on Vercel):** **https://babcock-cafeteria-planner.vercel.app**. [`web/`](web/) is a static version of the app. The trained models are exported to
  `web/data/model.json` (`python -m src.export_web`) and run directly in the browser through `web/planner.js`, which
  reproduces the Python predictions exactly (checked on 792 outputs: 0 differences). It needs no server, so Vercel
  hosts it as a static site (Root Directory: `web`).

The research behind the design is in [docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md). How to use the website: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## What is real and what is simulated

| Real | Simulated (until real records arrive) |
|---|---|
| **Survey of 46 Babcock students** (`data/survey/`): plan types, how often they eat each meal, weekend, exam and rain effects, arrival times, dish ratings | Total number of students on meal plans |
| The BUSA weekly menu (main menu + special diet), meal times, calendar structure, Sabbath, Friday vespers, Week of Prayer, public holidays | Plates served and arrivals per 30 minutes, generated from the survey's behaviour |
| **Daily weather in Ilishan-Remo since 2022** and the live forecast (Open-Meteo, free) | |

**What the survey showed:** 44 of 46 are on the 2-meal plan; students eat only about **half the lunches and suppers
they've paid for** and almost never breakfast; weekend lunches are busier than weekday ones; about half eat *less* in
exam weeks; rain strongly reduces turnout; rice is the favourite dish, while yam and cornflakes are the least liked.
`python -m src.survey` turns the answers into `data/survey/calibration.json`, blending each estimate with the earlier
guess (worth 10 answers) because 46 is a small sample.

No public dataset of Nigerian (or any) university meal counts exists; universities keep them internally. Our real
data on student behaviour comes from a **2-minute student survey**: one Google Form, see [`forms/HOW_TO_USE.md`](forms/HOW_TO_USE.md).
Its answers replace the simulation's guessed turnout rates, plan shares, weekend, exam and rain effects, and arrival
times. If Catering ever shares meal counts, the app can upload them (see the template in `forms/`) and retrain on them.

## Run the app (Windows PowerShell)

```powershell
cd "C:\Users\Adams\Desktop\ML Campus Meal Demand"
python -m venv .venv                      # skip if .venv already exists
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train                       # builds the data and trains the models (about 2 minutes)
streamlit run app.py                      # opens http://localhost:8501
```

The first app start trains automatically if no models exist. It needs internet once to download the weather
history (cached in `data/external/`); without internet the app still runs, using typical monthly weather.

## App pages

| Page | What the catering manager gets |
|---|---|
| **Weekly plan** | every meal for the next 1–14 days with the BUSA menu, live weather and head-counts filled in. Shows plates to cook (main + special diet), likely range, serving lines and the busiest half hour, with a CSV download. |
| **Plan one meal** | one meal in detail, serving lines per 30 minutes, and what-if scenarios (rain, event, fewer students) |
| **Model performance** | every model against the baselines on the unseen test weeks, forecast vs reality, the waste/shortage trade-off against the kitchen's current method, feature importance, and the staffing confusion matrix |
| **Data & real records** | data patterns, the data-quality audit, and **upload of real meal counts** (if Catering shares them, in the template's layout): the app checks its forecasts against them and retrains once 8+ weeks exist |
| **About** | the problem, the method, what's real vs simulated, limitations |

The sidebar sets the cost of a wasted plate and of an unserved student. The app turns these into τ, the share of meals the plan should fully serve.

## Results (survey-calibrated meal counts, real weather; test = the latest 26 weeks)

- **Plates:** Gradient Boosting has an average error of about 123 plates per meal (6 % WAPE). That is 58 % below the
  historical-average baseline and 63 % below "same as last week". Linear models are about 50 % worse because the
  survey's weekend, rain and exam effects interact. Random Forest scored slightly better on the test weeks, but
  gradient boosting won cross-validation, which is the rule we choose by.
- **How much to cook:** at τ ≈ 0.6 the plan wastes about 87 % less food than the kitchen's current rule ("last week + 10 %"),
  leaves fewer plates short and costs about two-thirds less. On the newest weeks the buffer covered fewer meals than τ, so the
  deployed buffer is re-learned from errors across all data, including the latest weeks.
- **Serving lines:** macro F1 ≈ 0.88 (Logistic Regression), with no Low ↔ High confusions.

## How the project maps to the course

| Course topic | Where |
|---|---|
| Wk 2: data structures, classes, dataclass-style records | `TurnoutRegressor`, baseline classes, `KitchenPlanner` |
| Wk 2–3: inspect, audit, clean messy data, `to_numeric(errors="coerce")`, duplicates | `src/data_prep.py`, notebook §2–3 |
| Wk 3: feature engineering, `groupby`, `pivot_table`, `np.select` | calendar and lag features, busy levels |
| Wk 2/4: `ColumnTransformer`, `OneHotEncoder(handle_unknown="ignore")`, `Pipeline`, imputation inside the pipeline | `src/models.py` |
| Wk 3: Linear, Ridge, Decision Tree regression; MAE, RMSE, R², residuals | notebook §9 |
| Wk 4: Logistic Regression, KNN (k 1–15), confusion matrix, precision/recall/F1, FP vs FN costs | notebook §12, staffing model |
| Wk 5: tree depth vs overfitting, SVM (C, kernel), `GridSearchCV` | notebook §9.4, §12 |
| Wk 4: time-aware cross-validation, leakage, `joblib`, `main()` script, project structure | `src/train.py` |

## Design decisions to defend

1. **Time-based split and `TimeSeriesSplit`**, never a random split: random splits leak the future.
2. **Turnout rate as the target:** students prepay and cannot cook, so demand = students on a plan × turnout.
3. **Models chosen by CV score; the test set is used once.** (Random Forest is better on the test weeks, but
   Gradient Boosting won cross-validation, and choosing by test score would be cheating.)
4. **Leakage columns excluded:** leftovers, sold-out and plates prepared are recorded after the decision.
5. **The fixed weekly menu carries no extra information** once the model knows the weekday and meal (tested in notebook §9.4).
6. **Cook quantity = forecast × buffer at τ:** the buffer is calibrated on unseen weeks; coverage must be re-checked regularly.

## Project structure

```
app.py                         Streamlit app
src/config.py                  paths, BUSA menu, costs, features
src/academic_calendar.py       date -> academic phase, holidays, Week of Prayer
src/weather.py                 real Ilishan-Remo weather (history + forecast) from Open-Meteo
src/survey.py                  student survey -> simulation assumptions (data/survey/calibration.json)
src/simulate.py                simulated meal log (survey-calibrated; prior guesses kept for blending)
src/data_prep.py               audit, cleaning, features, import of real meal counts
src/models.py                  pipeline, TurnoutRegressor, baselines, candidate models
src/train.py                   training script (python -m src.train [--real])
src/planner.py                 KitchenPlanner used by the app
src/plots.py                   report figures -> reports/figures/
src/export_web.py              exports the trained models to web/data/model.json for the website
web/                           static website for Vercel (index.html, planner.js = prediction engine, app.js)
notebooks/                     Colab notebook (+ its generator script; archive/ = first prototype)
forms/                         student survey script (one Google Form), how-to, meal-count template (simulated)
docs/MODEL_DESIGN.md           research brief
data/ models/ reports/         generated by src.train
```

## Limitations

Meal counts are simulated, so real accuracy is unknown until real records are used. A sold-out meal hides true demand.
A menu that never changes cannot reveal dish preferences. The staffing levels per busy level are assumptions.
Only aggregate counts are used, never individual students. The plan supports, and does not replace, the catering manager.
