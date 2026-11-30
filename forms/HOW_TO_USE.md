# Student survey (one Google Form, about 2 minutes)

`create_survey.gs` builds **one** anonymous Google Form for students, linked to a response spreadsheet.
Students without a meal plan finish after the first question; everyone else answers 8 short questions.

## Create it (2 minutes)

1. Go to <https://script.google.com> and click **New project**.
2. Delete the sample code, paste the whole of `create_survey.gs`, and click **Save**.
3. With `createSurvey` selected in the toolbar, click **Run**.
4. Approve the permission prompt. It only creates the form in your Drive.
5. Open **Execution log** at the bottom and copy the **link to SHARE** (the long `docs.google.com/forms/...` link).
   That's the only link you send out. Avoid the short `forms.gle` link: it fails to open on some phones.

Share it in class WhatsApp groups and through course reps. **Aim for 150+ responses**; more responses mean more
reliable numbers.

## What each question feeds in the model

| Question | Number it gives the model |
|---|---|
| Which meal plan are you on? | share of students on the 3-meal vs 2-meal plan |
| Special diet? | share of students on the special-diet list |
| Days per week you eat each meal | **turnout rate** for breakfast, lunch and supper, per plan type |
| Saturday meals / Sunday meals | the Sabbath and Sunday effects |
| What time you get to the cafeteria | share of arrivals in each 30-minute slot (serving-line staffing) |
| Exam weeks: more / same / less | the exam-week effect |
| Rain: how likely to skip (1–5) | the rain effect |
| Dish ratings (optional) | how much each dish type draws students, which the meal counts alone cannot show |

These replace the guessed numbers at the top of `src/simulate.py`, so the model learns from patterns that come
from real Babcock students.

## If Catering ever shares meal counts

Put them in the layout of `TEMPLATE_kitchen_records_SIMULATED.csv` (one row per meal; the numbers in the template
are **simulated**) and upload them on the app's **Data & real records** page. The app checks its forecasts against
them and, with 8+ weeks of records, can retrain on real counts.
