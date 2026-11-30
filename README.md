# Babcock Cafeteria Planner

This is our group project for BU-CSC 325 (Introduction to Machine Learning) at Babcock University.

It helps the cafeteria plan every breakfast, lunch and supper. For each meal it tells you:

- how many plates students will eat
- how many plates to cook, for the main menu and the special diet
- how many serving lines to open in each half hour

**Live site:** https://babcock-cafeteria-planner.vercel.app
**Notebook:** [`notebooks/babcock_meal_demand_colab.ipynb`](notebooks/babcock_meal_demand_colab.ipynb). Open it in Google Colab and press Run all.

## Where the data comes from

We couldn't get the cafeteria's own meal records, and we couldn't find any public dataset of university meal counts.
So we did this instead:

- **We surveyed 46 Babcock students** ([`data/survey/`](data/survey/)). The form asked about their meal plan, how
  often they eat each meal, weekends, exams, rain, what time they go, and which dishes they like.
- **We used those answers to simulate a meal log** from September 2022 to today.
- **The weather is real.** It's the daily weather for Ilishan-Remo from Open-Meteo, plus the live forecast.
- **The menu and calendar are real.** We used the BUSA weekly menu and the Babcock session: lectures, exams, breaks,
  Sabbath, Week of Prayer and public holidays.

Since the meal counts are simulated, we can't say how accurate it would be on real numbers yet. If Catering ever
shares their records, the app can take them (the template is in [`forms/`](forms/)) and retrain.

What the survey showed us: 44 of the 46 are on the 2-meal plan. Students eat only about half the lunches and suppers
they've paid for, and hardly ever breakfast. Weekend lunches are busier than weekday ones. About half eat less during
exams. Rain keeps a lot of people away. Rice is the favourite dish; yam and cornflakes are the least liked.

Because 46 answers is a small sample, each survey number is blended with our earlier guess instead of being used on
its own (`python -m src.survey`).

## How it works

1. **Clean the meal log.** The raw log is messy on purpose: duplicate rows, the same meal spelled different ways, two
   date formats, numbers saved as text and some impossible values.
2. **Predict the turnout rate**, meaning plates ÷ students on a meal plan, then multiply by how many students are on
   campus. This keeps term time and the holidays on the same scale.
3. **Compare models.** Two simple baselines, Linear Regression, Ridge, Decision Tree, Random Forest and Gradient
   Boosting. Each one is tuned with GridSearchCV and time-series cross-validation, and we pick the winner by its
   cross-validation score.
4. **Test once** on the last 26 weeks, which the model never saw during training.
5. **Decide how much to cook.** We add a buffer to the forecast. How big it is depends on what's worse: a wasted
   plate (₦700) or a student who doesn't get food (₦1,000).
6. **Plan the serving lines.** Each half hour is labelled Low, Medium or High (we compared Logistic Regression, KNN,
   Decision Tree and SVM), which means 2, 4 or 6 lines.

The research behind these choices is in [docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md).

## Results

On the 26 test weeks:

- **Plates:** Gradient Boosting is off by about 123 plates per meal on average, which is 6% of all plates. That's 58%
  better than the simple-average baseline and 63% better than "same as last week". Random Forest did slightly better
  on the test weeks, but Gradient Boosting won cross-validation, and that's the rule we pick by.
- **Cooking:** our plan wastes about 87% less food than the kitchen's usual "last week + 10%", leaves fewer plates
  short in total, and costs about two-thirds less.
- **Serving lines:** Logistic Regression gets a macro F1 of about 0.88, and it never mixes up a Low half hour with a
  High one.

## Three ways to use it

| | What it is |
|---|---|
| [Website](https://babcock-cafeteria-planner.vercel.app) | The easiest way in. The trained models are exported to `web/data/model.json` and run right in the browser through `web/planner.js`. We checked 792 outputs against the Python code and they all match. How to use it: [docs/USER_GUIDE.md](docs/USER_GUIDE.md) |
| Streamlit app (`app.py`) | The same tool, run on your own computer. It can also take real meal counts if Catering shares them. |
| Colab notebook | The full walkthrough: cleaning, features, every model and the evaluation. It takes about 2–5 minutes to run. We tested it on pandas 2.2 / scikit-learn 1.6 (what Colab uses) and pandas 3.1 / scikit-learn 1.9. |

## Running it yourself (Windows PowerShell)

```powershell
git clone https://github.com/DAMMMZZZYYY/babcock-cafeteria-planner.git
cd babcock-cafeteria-planner
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train          # builds the data and trains the models, about 2 minutes
streamlit run app.py         # opens http://localhost:8501
```

It needs internet once to download the weather history (it's saved in `data/external/` after that). Without
internet it still runs, using typical weather for each month.

To refresh the website after retraining, run `python -m src.export_web` and redeploy the `web/` folder.

## Course topics we used

| Topic | Where to find it |
|---|---|
| Classes and data structures (Week 2) | `TurnoutRegressor`, the baseline classes, `KitchenPlanner` |
| Inspecting and cleaning messy data (Weeks 2–3) | `src/data_prep.py`, notebook sections 2–3 |
| Feature engineering, `groupby`, `pivot_table`, `np.select` (Week 3) | calendar and "last week" features, busy levels |
| `ColumnTransformer`, `OneHotEncoder`, `Pipeline`, imputation (Weeks 2 and 4) | `src/models.py` |
| Linear, Ridge and Decision Tree regression; MAE, RMSE, R² (Week 3) | notebook section 9 |
| Logistic Regression, KNN, confusion matrix, precision/recall/F1 (Week 4) | notebook section 12, serving-line model |
| Tree depth and overfitting, SVM, `GridSearchCV` (Week 5) | notebook sections 9.4 and 12 |
| Time-aware cross-validation, leakage, `joblib`, project structure (Week 4) | `src/train.py` |

## Choices we made (and why)

- **We split by time, not at random.** A random split would let the model learn from future weeks.
- **We predict the turnout rate, not raw plates.** Students prepay and can't cook, so demand is basically students
  on a plan × how many show up.
- **We pick models by cross-validation and use the test set once.** Picking by test score would be cheating.
- **We left out leftovers, sold-out flags and plates prepared.** Those are only known after the meal.
- **The menu doesn't add anything on its own.** It repeats every week, so the weekday and meal already carry it
  (we tested this in notebook section 9.4). Dish preferences come from the survey instead.
- **The cooking buffer needs checking over time.** It's set from the model's past errors, so it should be re-checked
  as new weeks come in.

## Folders

```
app.py                       Streamlit app
src/config.py                paths, BUSA menu, costs, features
src/academic_calendar.py     date -> term phase, holidays, Week of Prayer
src/weather.py               Ilishan-Remo weather (history + forecast) from Open-Meteo
src/survey.py                survey answers -> settings for the simulation
src/simulate.py              builds the meal log from the survey
src/data_prep.py             checks, cleaning, features, importing real meal counts
src/models.py                pipeline, TurnoutRegressor, baselines, candidate models
src/train.py                 training script (python -m src.train)
src/planner.py               KitchenPlanner used by the app
src/plots.py                 report charts -> reports/figures/
src/export_web.py            exports the trained models for the website
web/                         the website (index.html, planner.js, app.js)
notebooks/                   Colab notebook and the script that builds it
forms/                       the survey script, how to use it, meal-count template
docs/                        research notes and the user guide
data/ models/ reports/       created by src.train
```

## Limits

- The meal counts are simulated, so we won't know the real accuracy until we test on real records.
- 46 survey answers is a small sample (margin of error about ±14 points).
- When a meal sells out, the real demand is hidden.
- How many lines to open for each busy level is our assumption.
- We only use totals, never data about individual students.
- It's meant to help the catering manager plan, not to replace their judgement.
