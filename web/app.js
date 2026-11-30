/* Babcock Cafeteria Planner: page logic (uses planner.js and data/model.json). */
(async function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmt = (n, d = 0) => Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const COLORS = { breakfast: "#2a78d6", lunch: "#eb6834", supper: "#1baf7a" };
  const LEVEL_COLORS = { Low: "#86b6ef", Medium: "#2a78d6", High: "#104281" };
  const charts = {};

  let data;
  try {
    data = await fetch("data/model.json").then((r) => r.json());
  } catch (e) {
    $("loading").textContent = "Could not load the model data.";
    return;
  }
  const P = Planner.create(data), cfg = data.config, meta = data.meta;
  const state = { waste: cfg.waste_cost, short: cfg.shortage_cost, forecast: null, edited: false };
  const tau = () => state.short / (state.short + state.waste);
  $("loading").remove();

  // ------------------------------------------------------------------ helpers
  function kpi(label, value, sub = "") {
    return `<div class="kpi"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div>` +
      (sub ? `<div class="sub">${esc(sub)}</div>` : "") + `</div>`;
  }
  function table(el, headers, rows, numeric = []) {
    const th = headers.map((h, i) => `<th class="${numeric.includes(i) ? "num" : ""}">${esc(h)}</th>`).join("");
    const tr = rows.map((r) => `<tr class="${r._class || ""}">` + r.map((c, i) =>
      `<td class="${numeric.includes(i) ? "num" : ""}">${c}</td>`).join("") + `</tr>`).join("");
    el.innerHTML = `<thead><tr>${th}</tr></thead><tbody>${tr}</tbody>`;
  }
  function chart(id, config) {
    if (charts[id]) charts[id].destroy();
    if (typeof Chart === "undefined") return;
    Chart.defaults.font.family = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
    Chart.defaults.color = "#52514e";
    charts[id] = new Chart($(id), config);
  }
  const grid = { color: "#e1e0d9" };
  const dayLabel = (iso) => {
    const d = P.parseDate(iso);
    return `${P.DAY_NAMES[P.weekday(d)].slice(0, 3)} ${d.getUTCDate()} ${d.toLocaleString("en-GB", { month: "short", timeZone: "UTC" })}`;
  };
  const todayIso = () => { const t = new Date(); return new Date(Date.UTC(t.getFullYear(), t.getMonth(), t.getDate())).toISOString().slice(0, 10); };
  const cap1 = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  // ------------------------------------------------------------------ cost inputs (shared)
  document.querySelectorAll(".cost").forEach((el) => {
    el.value = el.id.endsWith("waste") ? state.waste : state.short;
    el.addEventListener("input", () => {
      const v = Number(el.value);
      if (!(v > 0)) return;
      if (el.id.endsWith("waste")) state.waste = v; else state.short = v;
      document.querySelectorAll(".cost").forEach((o) => { if (o !== el) o.value = o.id.endsWith("waste") ? state.waste : state.short; });
      renderCurrent();
    });
  });

  // ------------------------------------------------------------------ weekly plan
  let weekCond = [];
  const startEl = $("w-start"), daysEl = $("w-days");
  for (let i = 1; i <= 14; i++) daysEl.insertAdjacentHTML("beforeend", `<option ${i === 7 ? "selected" : ""}>${i}</option>`);
  startEl.value = P.iso(P.addDays(P.parseDate(todayIso()), 1));
  function buildWeek() {
    const start = P.parseDate(startEl.value || todayIso());
    const dates = Array.from({ length: Number(daysEl.value) }, (_, i) => P.iso(P.addDays(start, i)));
    weekCond = P.defaultConditions(dates, state.forecast);
    state.edited = false;
    renderConditions();
    renderWeek();
  }
  function renderConditions() {
    const rows = weekCond.map((c, i) => [
      dayLabel(c.date),
      `<input type="number" data-i="${i}" data-k="plan_students" value="${c.plan_students}" min="0" step="50">`,
      `<input type="number" data-i="${i}" data-k="three_meal_share" value="${Math.round(c.three_meal_share * 100)}" min="0" max="100">`,
      `<input type="number" data-i="${i}" data-k="special_diet_students" value="${c.special_diet_students}" min="0" step="5">`,
      `<input type="checkbox" data-i="${i}" data-k="is_raining" ${c.is_raining ? "checked" : ""}>`,
      `<input type="number" data-i="${i}" data-k="temperature_c" value="${c.temperature_c}" step="0.5">`,
      `<input type="checkbox" data-i="${i}" data-k="campus_event" ${c.campus_event ? "checked" : ""}>`,
      `<input type="checkbox" data-i="${i}" data-k="public_holiday" ${c.public_holiday ? "checked" : ""}>`,
      esc(c.weather_source)]);
    table($("w-cond"), ["Day", "Students on plan", "On 3-meal plan %", "Special diet", "Rain", "Temp °C", "Campus event", "Public holiday", "Weather"], rows);
    $("w-cond").querySelectorAll("input").forEach((el) => el.addEventListener("input", () => {
      const c = weekCond[Number(el.dataset.i)], k = el.dataset.k;
      if (el.type === "checkbox") c[k] = el.checked;
      else c[k] = k === "three_meal_share" ? Number(el.value) / 100 : Number(el.value);
      state.edited = true;
      renderWeek();
    }));
  }
  let lastPlan = [];
  function renderWeek() {
    if (!weekCond.length) return;
    const plan = P.plan(weekCond, tau());
    lastPlan = plan;
    const first = P.parseDate(weekCond[0].date);
    $("w-info").textContent = `📅 ${cfg.phase_labels[P.academicPhase(first)]}, week ${P.weekOfSemester(first)} of the semester · ` +
      `🌦️ ${state.forecast ? "live weather forecast for Ilishan-Remo" : "typical weather for the month (no forecast available)"} · ` +
      `cooking to fully serve about ${pct(tau())} of meals (τ = ${tau().toFixed(2)})`;
    const total = plan.reduce((s, r) => s + r.cook_total, 0), eaten = plan.reduce((s, r) => s + r.expected_plates, 0);
    const special = plan.reduce((s, r) => s + r.cook_special_diet, 0);
    const busiest = plan.reduce((a, b) => (b.expected_plates > a.expected_plates ? b : a));
    const lines = plan.filter((r) => r.peak_lines !== null);
    $("w-kpis").innerHTML = kpi("Plates to cook", fmt(total), `${fmt(eaten)} expected to be eaten`) +
      kpi("Special diet plates", fmt(special)) +
      kpi("Busiest meal", `${fmt(busiest.expected_plates)} plates`, `${dayLabel(busiest.date)} ${busiest.meal}`) +
      (lines.length ? kpi("Most serving lines needed", String(Math.max(...lines.map((r) => r.peak_lines))),
        `${lines.filter((r) => r.peak_lines >= cfg.serving_lines.High).length} meals at full staffing`) : "");
    const days = [...new Set(plan.map((r) => r.date))];
    chart("w-chart", {
      type: "bar",
      data: { labels: days.map(dayLabel), datasets: cfg.meals.map((m) => ({
        label: m, backgroundColor: COLORS[m], borderColor: "#ffffff", borderWidth: 1.5, borderRadius: 3,
        data: days.map((d) => (plan.find((r) => r.date === d && r.meal === m) || {}).cook_total || 0) })) },
      options: { maintainAspectRatio: false, plugins: { legend: { position: "top", align: "start" },
        tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y)} plates` } } },
        scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, grid, ticks: { callback: (v) => fmt(v) } } } },
    });
    table($("w-table"), ["Day", "Meal", "Cook: main menu", "Cook: special diet", "Expected plates", "Likely range", "Serving lines (peak)", "Busiest at", "Main menu"],
      plan.map((r) => [dayLabel(r.date), cap1(r.meal), fmt(r.cook_main_menu), fmt(r.cook_special_diet), fmt(r.expected_plates),
        `${fmt(r.likely_low)} – ${fmt(r.likely_high)}`, r.peak_lines ?? "–", r.busiest_slot ?? "–",
        esc(r.main_dish.length > 40 ? r.main_dish.slice(0, 39) + "…" : r.main_dish)]), [2, 3, 4, 6]);
    if (lines.length) {
      table($("w-lines"), ["Day", "Meal", "First 30 min", "Second 30 min", "Third 30 min", "Last 30 min"],
        plan.map((r) => [dayLabel(r.date), cap1(r.meal), ...r.slots.map((s) =>
          `<span class="badge" style="background:${LEVEL_COLORS[s.busy_level]}">${s.busy_level}</span> ${s.serving_lines} lines <span class="note">${s.slot}</span>`)]));
      $("w-lines-note").textContent = `Assumed staffing: Low → ${cfg.serving_lines.Low} lines, Medium → ${cfg.serving_lines.Medium}, ` +
        `High → ${cfg.serving_lines.High} (High = ${fmt(cfg.high_arrivals)}+ students arriving in 30 minutes).`;
    }
  }
  startEl.addEventListener("change", buildWeek);
  daysEl.addEventListener("change", buildWeek);
  $("w-csv").addEventListener("click", () => {
    const cols = ["date", "meal", "main_dish", "expected_plates", "likely_low", "likely_high", "cook_main_menu",
      "cook_special_diet", "cook_total", "peak_lines", "busiest_slot"];
    const csv = [cols.join(",")].concat(lastPlan.map((r) => cols.map((c) => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(","))).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = `kitchen_plan_${weekCond[0].date}.csv`;
    a.click();
  });

  // ------------------------------------------------------------------ one meal
  let meal = "breakfast";
  $("m-meal").innerHTML = cfg.meals.map((m) => `<button type="button" data-m="${m}">${cap1(m)} <span class="note">${cfg.meal_times[m]}</span></button>`).join("");
  $("m-meal").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { meal = b.dataset.m; renderMeal(); }));
  $("m-date").value = P.iso(P.addDays(P.parseDate(todayIso()), 1));
  function mealDefaults() {
    const c = P.defaultConditions([$("m-date").value || todayIso()], state.forecast)[0];
    $("m-students").value = c.plan_students; $("m-share").value = Math.round(c.three_meal_share * 100);
    $("m-special").value = c.special_diet_students; $("m-rain").checked = c.is_raining;
    $("m-event").checked = false; $("m-holiday").checked = c.public_holiday; $("m-temp").value = c.temperature_c;
    $("m-info").textContent = `📅 ${cfg.phase_labels[P.academicPhase(P.parseDate(c.date))]} · weather: ${c.weather_source}`;
    renderMeal();
  }
  function mealCond() {
    return { date: $("m-date").value || todayIso(), plan_students: Number($("m-students").value), three_meal_share: Number($("m-share").value) / 100,
      special_diet_students: Number($("m-special").value), is_raining: $("m-rain").checked, temperature_c: Number($("m-temp").value),
      campus_event: $("m-event").checked, public_holiday: $("m-holiday").checked };
  }
  function renderMeal() {
    $("m-meal").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.m === meal));
    const base = mealCond(), pick = (cond) => P.plan([cond], tau()).find((r) => r.meal === meal);
    const r = pick(base);
    const d = P.parseDate(base.date);
    $("m-title").textContent = `${cap1(meal)} · ${P.DAY_NAMES[P.weekday(d)]} ${d.getUTCDate()} ${d.toLocaleString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" })}`;
    $("m-menu").innerHTML = `<b>Main menu:</b> ${esc(r.main_dish)}<br><b>Special diet:</b> ${esc(r.special_diet_dish)}`;
    $("m-kpis").innerHTML = kpi("Expected plates", fmt(r.expected_plates), `likely ${fmt(r.likely_low)} – ${fmt(r.likely_high)}`) +
      kpi("Cook: main menu", fmt(r.cook_main_menu)) + kpi("Cook: special diet", fmt(r.cook_special_diet));
    if (r.slots.length) chart("m-chart", {
      type: "bar",
      data: { labels: r.slots.map((s) => s.slot), datasets: [{ label: "Serving lines", data: r.slots.map((s) => s.serving_lines),
        backgroundColor: r.slots.map((s) => LEVEL_COLORS[s.busy_level]), borderRadius: 4, maxBarThickness: 64 }] },
      options: { maintainAspectRatio: false, plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => `${r.slots[c.dataIndex].busy_level}: ${c.parsed.y} lines` } } },
        scales: { y: { min: 0, max: 6, ticks: { stepSize: 2 }, grid, title: { display: true, text: "Serving lines" } }, x: { grid: { display: false } } } },
    });
    const scenarios = [["This plan", base],
      [base.is_raining ? "It stays dry" : "It rains", { ...base, is_raining: !base.is_raining }],
      [base.campus_event ? "No campus event" : "A campus event", { ...base, campus_event: !base.campus_event }],
      ["10% fewer students on campus", { ...base, plan_students: Math.trunc(base.plan_students * 0.9) }]];
    table($("m-whatif"), ["Scenario", "Expected plates", "Change", "Cook (total)"], scenarios.map(([name, c]) => {
      const x = pick(c), ch = x.expected_plates - r.expected_plates;
      return [esc(name), fmt(x.expected_plates), (ch > 0 ? "+" : "") + fmt(ch), fmt(x.cook_total)];
    }), [1, 2, 3]);
    $("m-text").innerHTML = `Based on the records so far, we expect about <b>${fmt(r.expected_plates)} plates</b>. Cooking ` +
      `<b>${fmt(r.cook_main_menu)} main-menu plates</b> and <b>${fmt(r.cook_special_diet)} special-diet plates</b> should fully serve ` +
      `students on about ${pct(r.tau_used)} of meals like this. This supports, and does not replace, the catering manager's judgement.`;
  }
  $("m-date").addEventListener("change", mealDefaults);
  ["m-students", "m-share", "m-special", "m-rain", "m-event", "m-holiday", "m-temp"].forEach((id) => $(id).addEventListener("input", renderMeal));

  // ------------------------------------------------------------------ performance
  function renderPerformance() {
    const rep = data.reports, pm = meta.plates_model, base = meta.baseline_test_MAE["Historical average"];
    const source = meta.source === "simulated" && meta.survey_responses
      ? `meal records simulated from a survey of ${meta.survey_responses} students` : `${meta.source} meal records`;
    $("p-lead").textContent = `Trained on ${source} from ${meta.history[0]} to ${meta.history[1]}. Every model was tuned with ` +
      `time-series cross-validation, the winner was chosen by its cross-validation score, and it was tested once on the most recent ` +
      `weeks (${meta.test_period[0]} to ${meta.test_period[1]}), which it had never seen.`;
    const cur = rep.cook.find((r) => r.plan.startsWith("Kitchen"));
    const buf = rep.cook.find((r) => r.plan === "Forecast + buffer, tau = 0.6");
    $("p-kpis").innerHTML = kpi("Average error", `${fmt(pm.test.MAE)} plates`, `${pm.test["WAPE %"].toFixed(1)}% of plates (WAPE)`) +
      kpi("vs simple baseline", pct(pm.test.MAE / base - 1), "error vs historical average") +
      (cur && buf ? kpi("Food waste", pct(buf["plates wasted"] / cur["plates wasted"] - 1), `cost ${pct(buf["cost (naira)"] / cur["cost (naira)"] - 1)} vs current method`) : "") +
      (meta.staffing_F1 ? kpi("Staffing model F1", meta.staffing_F1.toFixed(2), meta.staffing_model) : "");
    table($("p-reg"), ["Model", "CV MAE", "Train MAE", "Test MAE", "Test RMSE", "Test R²", "Test WAPE %", "Test bias"],
      rep.regression.map((r) => Object.assign([esc(r.model), fmt(r["CV MAE"], 1), fmt(r["train MAE"], 1), fmt(r["test MAE"], 1),
        fmt(r["test RMSE"], 1), r["test R2"].toFixed(3), r["test WAPE %"].toFixed(1), fmt(r["test bias"], 1)],
        { _class: r.model === pm.name ? "best" : "" })), [1, 2, 3, 4, 5, 6, 7]);
    const reg = [...rep.regression].sort((a, b) => a["test MAE"] - b["test MAE"]);
    chart("p-chart", {
      type: "bar",
      data: { labels: reg.map((r) => r.model), datasets: [{ data: reg.map((r) => r["test MAE"]), borderRadius: 4,
        backgroundColor: reg.map((r) => (r.model === pm.name ? "#2a78d6" : "#d3d2cb")) }] },
      options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => `${fmt(c.parsed.x, 1)} plates` } } },
        scales: { x: { grid, title: { display: true, text: "Test MAE (plates, lower is better)" } }, y: { grid: { display: false } } } },
    });
    const errRows = (rows, key) => rows.map((r) => [esc(cap1(String(r[key] || r["Unnamed: 0"]).replace(/_/g, " "))), fmt(r.MAE, 1), r["WAPE %"].toFixed(1), fmt(r.bias, 1)]);
    table($("p-meal"), ["Meal", "MAE", "WAPE %", "Bias"], errRows(rep.by_meal, "Unnamed: 0"), [1, 2, 3]);
    table($("p-phase"), ["Phase", "MAE", "WAPE %", "Bias"], errRows(rep.by_phase, "Unnamed: 0"), [1, 2, 3]);
    $("p-cook-lead").innerHTML = `The kitchen cooks the forecast plus a buffer learned from how wrong the model was on weeks it had not seen. ` +
      `<b>τ</b> is the share of meals the plan should fully serve; the best τ is shortage cost ÷ (shortage + waste cost) = ` +
      `<b>${meta.tau_default.toFixed(2)}</b> with the default costs. Coverage close to τ means the buffer is well calibrated.`;
    table($("p-cook"), ["Plan", "Plates wasted", "Plates short", "Meals with a shortage %", "Cost (₦)", "Coverage %"],
      rep.cook.map((r) => [esc(r.plan), fmt(r["plates wasted"]), fmt(r["plates short"]), r["meals with a shortage %"].toFixed(1),
        fmt(r["cost (naira)"]), r["coverage %"] === null || r["coverage %"] === undefined ? "–" : r["coverage %"].toFixed(1)]), [1, 2, 3, 4, 5]);
    table($("p-clf"), ["Model", "CV macro F1", "Train macro F1", "Test macro F1", "Best parameters"],
      rep.classifier.map((r) => Object.assign([esc(r.model), r["CV macro F1"].toFixed(3), r["train macro F1"].toFixed(3),
        r["test macro F1"].toFixed(3), esc(r["best params"])], { _class: r.model === meta.staffing_model ? "best" : "" })), [1, 2, 3]);
    const rp = rep.staffing.report || {};
    table($("p-report"), ["Level", "Precision", "Recall", "F1", "Slots"], cfg.levels.filter((l) => rp[l]).map((l) =>
      [l, rp[l].precision.toFixed(2), rp[l].recall.toFixed(2), rp[l]["f1-score"].toFixed(2), fmt(rp[l].support)]), [1, 2, 3, 4]);
  }

  // ------------------------------------------------------------------ data & survey
  function renderData() {
    const s = data.survey, rep = data.reports;
    if (s && s.responses) {
      $("d-lead").textContent = `${s.responses} anonymous answers from Babcock students. They set the behaviour behind the meal log ` +
        `the models learn from (each estimate blended with an earlier estimate, because the sample is small). Weather is real ` +
        `(Open-Meteo, Ilishan-Remo); the meal counts themselves are simulated from this behaviour.`;
      const exam = s.exam || {}, examTotal = Object.values(exam).reduce((a, b) => a + b, 0);
      $("d-kpis").innerHTML = kpi("Responses", String(s.responses)) + kpi("On the 2-meal plan", pct(s.two_meal_share)) +
        kpi("Lunches eaten (2-meal plan)", pct(s.two_meal_lunch_rate), "share of paid lunches actually eaten") +
        kpi("Eat less in exam weeks", examTotal ? pct((exam["Less often"] || 0) / examTotal) : "–");
      chart("d-days", { type: "bar",
        data: { labels: cfg.meals.map(cap1), datasets: [{ data: cfg.meals.map((m) => s.days[m]), backgroundColor: cfg.meals.map((m) => COLORS[m]), borderRadius: 4, maxBarThickness: 70 }] },
        options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 7, grid }, x: { grid: { display: false } } } } });
      chart("d-weekend", { type: "bar",
        data: { labels: ["Saturday", "Sunday"], datasets: cfg.meals.map((m) => ({ label: m, backgroundColor: COLORS[m], borderRadius: 4,
          data: ["saturday", "sunday"].map((d) => s.weekend[d][m] * 100) })) },
        options: { maintainAspectRatio: false, plugins: { legend: { position: "top", align: "start" } },
          scales: { y: { min: 0, max: 100, grid, ticks: { callback: (v) => v + "%" } }, x: { grid: { display: false } } } } });
      const dish = Object.entries(s.dish_scores || {}).sort((a, b) => b[1] - a[1]);
      chart("d-dish", { type: "bar",
        data: { labels: dish.map(([k]) => cap1(k)), datasets: [{ data: dish.map(([, v]) => v), backgroundColor: "#2a78d6", borderRadius: 4 }] },
        options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { grid, min: 0 }, y: { grid: { display: false } } } } });
      table($("d-changes"), ["Assumption", "First estimate", "Used (survey blended)"],
        s.changes.map(([a, b, c]) => [esc(a), b.toFixed(2), c === null ? "–" : c.toFixed(2)]), [1, 2]);
    }
    const a = rep.audit.audit || {}, c = rep.audit.cleaning || {};
    table($("d-audit"), ["Problem found in the raw log", "Count"], [["Rows", fmt(a.rows)], ["Duplicate rows", a.duplicate_rows],
      ["Spellings of the meal name", a.meal_spellings], ["Missing plate counts", a.missing_target],
      ["Negative plate counts", a.negative_target], ["Impossible temperatures", a.impossible_temperature]], [1]);
    table($("d-clean"), ["What the cleaning step did", "Rows"], Object.entries(c).map(([k, v]) => [esc(cap1(k.replace(/_/g, " "))), fmt(v)]), [1]);
    const raw = meta.repo.replace("github.com", "raw.githubusercontent.com") + "/main/";
    $("d-links").innerHTML = [
      ["Student survey answers (46 responses)", raw + "data/survey/survey_responses.csv"],
      ["Raw (messy) meal log", raw + "data/raw/meal_log_raw.csv"],
      ["Cleaned meal log with features", raw + "data/processed/meal_log_clean.csv"],
      ["Arrivals per 30-minute slot", raw + "data/raw/slot_counts.csv"],
      ["Daily weather, Ilishan-Remo (Open-Meteo)", raw + "data/external/weather_ilishan_remo.csv"],
      ["All data (GitHub folder)", meta.repo + "/tree/main/data"],
      ["Colab notebook", meta.repo + "/blob/main/notebooks/babcock_meal_demand_colab.ipynb"],
    ].map(([t, u]) => `<li><a href="${u}" target="_blank" rel="noopener">${esc(t)}</a></li>`).join("");
  }

  // ------------------------------------------------------------------ about
  function renderAbout() {
    const pm = meta.plates_model;
    $("about").innerHTML = `
      <p><b>Problem.</b> Babcock's cafeteria cooks for thousands of students three times a day. Cooking too much wastes food;
      cooking too little leaves students unserved and makes queues longer. This system forecasts each meal and turns the forecast into
      a cooking and staffing plan.</p>
      <h3>What it decides for every meal</h3>
      <table><tr><th>Decision</th><th>How</th></tr>
      <tr><td>How many plates will be eaten?</td><td>${esc(pm.name)} regression on the <i>turnout rate</i> (plates ÷ students on a meal plan) × students on campus</td></tr>
      <tr><td>How many to cook?</td><td>Forecast + a buffer learned from the model's errors on unseen weeks, at τ = shortage cost ÷ (shortage + waste cost)</td></tr>
      <tr><td>Special diet</td><td>Dietician-approved list × average special-diet turnout for that meal and phase</td></tr>
      <tr><td>How many serving lines?</td><td>${esc(meta.staffing_model || "")} classifier: busy level (Low / Medium / High) for each 30 minutes</td></tr></table>
      <h3>What is real and what is simulated</h3>
      <table><tr><th>Real</th><th>Simulated</th></tr>
      <tr><td>Survey of ${meta.survey_responses || 0} Babcock students: plan types, how often they eat each meal, weekend, exam and rain habits, arrival times, dish ratings</td><td>Total number of students on meal plans</td></tr>
      <tr><td>BUSA weekly menu (main + special diet), meal times, academic calendar, Sabbath, vespers, public holidays</td><td>Plates served and arrivals per 30 minutes, generated from the survey's behaviour</td></tr>
      <tr><td>Daily weather in Ilishan-Remo since 2022 and the live forecast (Open-Meteo)</td><td></td></tr></table>
      <h3>Method (BU-CSC 325)</h3>
      <p>Cleaning a messy meal log; feature engineering with leakage-safe "last week" features; a ColumnTransformer + Pipeline;
      two baselines; Linear, Ridge, Decision Tree, Random Forest and Gradient Boosting regressors; Logistic Regression, KNN, Decision Tree
      and SVM classifiers tuned with GridSearchCV and TimeSeriesSplit; models chosen by cross-validation, and one honest test on the
      latest weeks. The trained models run directly in your browser on this site.</p>
      <h3>Limitations</h3>
      <p>The meal counts are simulated from the survey, so accuracy on real counts is unknown until real records are used. The survey has
      46 answers (margin of error about ±14 points). With a weekly menu that never changes, meal counts cannot show which dishes students prefer,
      so the survey ratings were used instead. Staffing levels per busy level are assumptions.</p>
      <p><b>Responsible use.</b> Only aggregate counts are used, never individual students. The plan supports, and does not replace, the catering manager's judgement.</p>
      <p><a href="${meta.repo}" target="_blank" rel="noopener">Source code and data on GitHub</a></p>`;
  }

  // ------------------------------------------------------------------ tabs
  const renderers = { plan: renderWeek, meal: renderMeal };
  function currentTab() { return (location.hash || "#plan").slice(1); }
  function renderCurrent() { (renderers[currentTab()] || (() => {}))(); }
  function show() {
    const t = ["plan", "meal", "performance", "data", "about"].includes(currentTab()) ? currentTab() : "plan";
    document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== "tab-" + t));
    document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("active", a.dataset.tab === t));
    if (t === "plan") renderWeek();
    if (t === "meal") renderMeal();
    window.scrollTo(0, 0);
  }
  window.addEventListener("hashchange", show);

  buildWeek();
  mealDefaults();
  renderPerformance();
  renderData();
  renderAbout();
  show();
  Planner.fetchForecast(data).then((f) => {
    if (!f) return;
    state.forecast = f;
    if (!state.edited) buildWeek();
    mealDefaults();
    show();
  });
})();
