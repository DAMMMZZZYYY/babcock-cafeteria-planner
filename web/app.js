/* Babcock Cafeteria Planner: page logic (uses planner.js and data/model.json). */
(async function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmt = (n, d = 0) => Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const COLORS = { breakfast: "#2a78d6", lunch: "#eb6834", supper: "#1baf7a" };
  const LEVEL_COLORS = { Low: "#9cc3f2", Medium: "#2a78d6", High: "#0d3468" };
  const TABS = ["plan", "meal", "performance", "data", "guide", "about"];
  const reduceMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const charts = {};

  // ------------------------------------------------------------------ page chrome (works before the data loads)
  const topbar = $("topbar");
  const onScroll = () => topbar.classList.toggle("scrolled", window.scrollY > 4);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  document.querySelector(".skip").addEventListener("click", (e) => { e.preventDefault(); $("main").focus(); });

  if (typeof Chart !== "undefined") {
    Chart.defaults.font.family = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
    Chart.defaults.color = "#4a4945";
    Chart.defaults.plugins.tooltip.backgroundColor = "#0f1115";
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.tooltip.cornerRadius = 8;
    Chart.defaults.plugins.legend.labels.boxWidth = 12;
    Chart.defaults.plugins.legend.labels.boxHeight = 12;
    if (reduceMotion) Chart.defaults.animation = false;
    else { Chart.defaults.animation.duration = 550; Chart.defaults.animation.easing = "easeOutQuart"; }
  }

  let data;
  try {
    data = await fetch("data/model.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
  } catch (e) {
    $("loading").innerHTML = `<div class="card">Couldn't load the model. Check your connection and refresh the page.</div>`;
    return;
  }
  const P = Planner.create(data), cfg = data.config, meta = data.meta;
  const state = { waste: cfg.waste_cost, short: cfg.shortage_cost, forecast: null, edited: false };
  const tau = () => state.short / (state.short + state.waste);
  $("loading").remove();

  // ------------------------------------------------------------------ helpers
  const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const chip = (name, text) => `<span class="chip">${icon(name)}${esc(text)}</span>`;
  function setOnce(el, html) { if (el._html !== html) { el._html = html; el.innerHTML = html; } }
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
  // Charts are updated in place so bars glide to their new height instead of redrawing from zero.
  function chart(id, config) {
    if (typeof Chart === "undefined") return;
    const c = charts[id];
    if (c && c.config.type === config.type) {
      c.data.labels = config.data.labels;
      config.data.datasets.forEach((ds, i) => {
        if (c.data.datasets[i]) Object.assign(c.data.datasets[i], ds); else c.data.datasets.push(ds);
      });
      c.data.datasets.length = config.data.datasets.length;
      c.options = config.options;
      c.update();
      return;
    }
    if (c) c.destroy();
    charts[id] = new Chart($(id), config);
  }
  const grid = { color: "#e9e8e2" };
  const dayLabel = (iso) => {
    const d = P.parseDate(iso);
    return `${P.DAY_NAMES[P.weekday(d)].slice(0, 3)} ${d.getUTCDate()} ${d.toLocaleString("en-GB", { month: "short", timeZone: "UTC" })}`;
  };
  const todayIso = () => { const t = new Date(); return new Date(Date.UTC(t.getFullYear(), t.getMonth(), t.getDate())).toISOString().slice(0, 10); };
  const cap1 = (s) => s.charAt(0).toUpperCase() + s.slice(1);
  const phaseText = (d) => {
    const w = P.weekOfSemester(d), label = cfg.phase_labels[P.academicPhase(d)];
    return w ? `${label}, week ${w}` : label;
  };

  // ------------------------------------------------------------------ number count-up
  const lastValues = new Map();
  function parseNum(text) {
    const m = text.match(/-?\d[\d,]*(\.\d+)?/);
    if (!m) return null;
    return { pre: text.slice(0, m.index), post: text.slice(m.index + m[0].length),
      value: parseFloat(m[0].replace(/,/g, "")), dec: m[1] ? m[1].length - 1 : 0 };
  }
  function countTo(el, from, p, ms) {
    cancelAnimationFrame(el._raf);
    const show = (v) => { el.textContent = p.pre + (p.dec ? v.toFixed(p.dec) : fmt(Math.round(v))) + p.post; };
    if (reduceMotion || from === p.value) { show(p.value); return; }
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3);
      show(from + (p.value - from) * e);
      if (k < 1) el._raf = requestAnimationFrame(step);
    };
    show(from);
    el._raf = requestAnimationFrame(step);
  }
  function setKpis(el, html) {
    el.innerHTML = html;
    el.querySelectorAll(".value").forEach((v, i) => {
      const key = el.id + ":" + i, p = parseNum(v.textContent);
      v.dataset.final = v.textContent;
      if (!p) { lastValues.delete(key); return; }
      const from = lastValues.has(key) ? lastValues.get(key) : p.value;
      lastValues.set(key, p.value);
      countTo(v, from, p, 320);
    });
  }
  function replayCounts(section) {
    section.querySelectorAll(".kpis .value").forEach((v) => {
      const p = parseNum(v.dataset.final || v.textContent);
      if (p) countTo(v, 0, p, 650);
    });
  }
  function replayCharts(section) {
    if (reduceMotion) return;
    setTimeout(() => section.querySelectorAll("canvas").forEach((cv) => {
      const c = charts[cv.id];
      if (c) { c.reset(); c.update(); }
    }), 60);
  }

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
      `<input type="number" data-i="${i}" data-k="plan_students" value="${c.plan_students}" min="0" step="50" aria-label="Students on ${dayLabel(c.date)}">`,
      `<input type="number" data-i="${i}" data-k="three_meal_share" value="${Math.round(c.three_meal_share * 100)}" min="0" max="100" aria-label="3-meal plan % on ${dayLabel(c.date)}">`,
      `<input type="number" data-i="${i}" data-k="special_diet_students" value="${c.special_diet_students}" min="0" step="5" aria-label="Special diet students on ${dayLabel(c.date)}">`,
      `<input type="checkbox" data-i="${i}" data-k="is_raining" ${c.is_raining ? "checked" : ""} aria-label="Rain on ${dayLabel(c.date)}">`,
      `<input type="number" data-i="${i}" data-k="temperature_c" value="${c.temperature_c}" step="0.5" aria-label="Temperature on ${dayLabel(c.date)}">`,
      `<input type="checkbox" data-i="${i}" data-k="campus_event" ${c.campus_event ? "checked" : ""} aria-label="Campus event on ${dayLabel(c.date)}">`,
      `<input type="checkbox" data-i="${i}" data-k="public_holiday" ${c.public_holiday ? "checked" : ""} aria-label="Public holiday on ${dayLabel(c.date)}">`,
      c.weather_source === "forecast" ? "Forecast" : "Typical"]);
    table($("w-cond"), ["Day", "Students", "3-meal %", "Special diet", "Rain", "Temp °C", "Event", "Holiday", "Weather"], rows);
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
    setOnce($("w-info"), chip("calendar", phaseText(first)) +
      chip("cloud", state.forecast ? "Live weather forecast" : "Typical weather for the month") +
      chip("target", `Aims to fully serve ${pct(tau())} of meals`));
    const total = plan.reduce((s, r) => s + r.cook_total, 0), eaten = plan.reduce((s, r) => s + r.expected_plates, 0);
    const special = plan.reduce((s, r) => s + r.cook_special_diet, 0);
    const busiest = plan.reduce((a, b) => (b.expected_plates > a.expected_plates ? b : a));
    const lines = plan.filter((r) => r.peak_lines !== null);
    const full = lines.filter((r) => r.peak_lines >= cfg.serving_lines.High).length;
    setKpis($("w-kpis"), kpi("Plates to cook", fmt(total), `${fmt(eaten)} likely eaten`) +
      kpi("Special diet", fmt(special), "plates") +
      kpi("Busiest meal", `${fmt(busiest.expected_plates)}`, `${dayLabel(busiest.date)}, ${busiest.meal}`) +
      (lines.length ? kpi("Most lines at once", String(Math.max(...lines.map((r) => r.peak_lines))),
        full ? `${full} meal${full === 1 ? "" : "s"} need all ${cfg.serving_lines.High}` : "no meal needs all lines") : ""));
    const days = [...new Set(plan.map((r) => r.date))];
    chart("w-chart", {
      type: "bar",
      data: { labels: days.map(dayLabel), datasets: cfg.meals.map((m) => ({
        label: cap1(m), backgroundColor: COLORS[m], borderColor: "#ffffff", borderWidth: 1.5, borderRadius: 4,
        data: days.map((d) => (plan.find((r) => r.date === d && r.meal === m) || {}).cook_total || 0) })) },
      options: { maintainAspectRatio: false, plugins: { legend: { position: "top", align: "start" },
        tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y)} plates` } } },
        scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, grid, ticks: { callback: (v) => fmt(v) } } } },
    });
    table($("w-table"), ["Day", "Meal", "Cook: main menu", "Cook: special diet", "Expected plates", "Likely range", "Serving lines", "Busiest at", "Menu"],
      plan.map((r) => [dayLabel(r.date), cap1(r.meal), fmt(r.cook_main_menu), fmt(r.cook_special_diet), fmt(r.expected_plates),
        `${fmt(r.likely_low)} – ${fmt(r.likely_high)}`, r.peak_lines ?? "–", r.busiest_slot ?? "–",
        esc(r.main_dish.length > 40 ? r.main_dish.slice(0, 39) + "…" : r.main_dish)]), [2, 3, 4, 6]);
    if (lines.length) {
      table($("w-lines"), ["Day", "Meal", "1st half hour", "2nd", "3rd", "4th"],
        plan.map((r) => [dayLabel(r.date), cap1(r.meal), ...r.slots.map((s) =>
          `<span class="badge ${s.busy_level}">${s.busy_level}</span> ${s.serving_lines} lines <span class="note">${s.slot}</span>`)]));
      $("w-lines-note").textContent = `Low = ${cfg.serving_lines.Low} lines, Medium = ${cfg.serving_lines.Medium}, ` +
        `High = ${cfg.serving_lines.High}. High means ${fmt(cfg.high_arrivals)}+ students arriving in half an hour.`;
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
    const btn = $("w-csv"), label = btn.innerHTML;
    btn.classList.add("done");
    btn.innerHTML = `${icon("download")}Downloaded`;
    clearTimeout(btn._t);
    btn._t = setTimeout(() => { btn.classList.remove("done"); btn.innerHTML = label; }, 2000);
  });

  // ------------------------------------------------------------------ one meal
  let meal = "lunch";
  $("m-meal").innerHTML = cfg.meals.map((m) => `<button type="button" data-m="${m}" aria-pressed="false">${cap1(m)}<small>${cfg.meal_times[m]}</small></button>`).join("");
  $("m-meal").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { meal = b.dataset.m; renderMeal(); }));
  $("m-date").value = P.iso(P.addDays(P.parseDate(todayIso()), 1));
  function mealDefaults() {
    const c = P.defaultConditions([$("m-date").value || todayIso()], state.forecast)[0];
    $("m-students").value = c.plan_students; $("m-share").value = Math.round(c.three_meal_share * 100);
    $("m-special").value = c.special_diet_students; $("m-rain").checked = c.is_raining;
    $("m-event").checked = false; $("m-holiday").checked = c.public_holiday; $("m-temp").value = c.temperature_c;
    setOnce($("m-info"), chip("calendar", phaseText(P.parseDate(c.date))) +
      chip("cloud", c.weather_source === "forecast" ? "Weather forecast" : "Typical weather"));
    renderMeal();
  }
  function mealCond() {
    return { date: $("m-date").value || todayIso(), plan_students: Number($("m-students").value), three_meal_share: Number($("m-share").value) / 100,
      special_diet_students: Number($("m-special").value), is_raining: $("m-rain").checked, temperature_c: Number($("m-temp").value),
      campus_event: $("m-event").checked, public_holiday: $("m-holiday").checked };
  }
  function renderMeal() {
    $("m-meal").querySelectorAll("button").forEach((b) => {
      const on = b.dataset.m === meal;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    });
    const base = mealCond(), pick = (cond) => P.plan([cond], tau()).find((r) => r.meal === meal);
    const r = pick(base);
    const d = P.parseDate(base.date);
    $("m-title").textContent = `${cap1(meal)}, ${P.DAY_NAMES[P.weekday(d)]} ${d.getUTCDate()} ${d.toLocaleString("en-GB", { month: "long", timeZone: "UTC" })}`;
    $("m-menu").innerHTML = `<b>Menu:</b> ${esc(r.main_dish)}<br><b>Special diet:</b> ${esc(r.special_diet_dish)}`;
    setKpis($("m-kpis"), kpi("Expected plates", fmt(r.expected_plates), `usually ${fmt(r.likely_low)} – ${fmt(r.likely_high)}`) +
      kpi("Cook: main menu", fmt(r.cook_main_menu)) + kpi("Cook: special diet", fmt(r.cook_special_diet)));
    $("m-text").innerHTML = `Cook <b>${fmt(r.cook_main_menu)}</b> main menu and <b>${fmt(r.cook_special_diet)}</b> special diet plates. ` +
      (r.peak_lines ? `Open up to <b>${r.peak_lines} lines</b>, busiest at ${r.busiest_slot}.` : "");
    if (r.slots.length) chart("m-chart", {
      type: "bar",
      data: { labels: r.slots.map((s) => s.slot), datasets: [{ label: "Serving lines", data: r.slots.map((s) => s.serving_lines),
        backgroundColor: r.slots.map((s) => LEVEL_COLORS[s.busy_level]), borderRadius: 6, maxBarThickness: 64 }] },
      options: { maintainAspectRatio: false, plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => `${r.slots[c.dataIndex].busy_level}: ${c.parsed.y} lines` } } },
        scales: { y: { min: 0, max: 6, ticks: { stepSize: 2 }, grid, title: { display: true, text: "Lines" } }, x: { grid: { display: false } } } },
    });
    const scenarios = [["As planned", base],
      [base.is_raining ? "It stays dry" : "It rains", { ...base, is_raining: !base.is_raining }],
      [base.campus_event ? "No event" : "Campus event", { ...base, campus_event: !base.campus_event }],
      ["10% fewer students", { ...base, plan_students: Math.trunc(base.plan_students * 0.9) }]];
    table($("m-whatif"), ["", "Expected", "Change", "Cook"], scenarios.map(([name, c]) => {
      const x = pick(c), ch = x.expected_plates - r.expected_plates;
      return [esc(name), fmt(x.expected_plates), ch === 0 ? "–" : (ch > 0 ? "+" : "") + fmt(ch), fmt(x.cook_total)];
    }), [1, 2, 3]);
  }
  $("m-date").addEventListener("change", mealDefaults);
  ["m-students", "m-share", "m-special", "m-rain", "m-event", "m-holiday", "m-temp"].forEach((id) => $(id).addEventListener("input", renderMeal));

  // ------------------------------------------------------------------ results
  function renderPerformance() {
    const rep = data.reports, pm = meta.plates_model, base = meta.baseline_test_MAE["Historical average"];
    const source = meta.source === "simulated" && meta.survey_responses
      ? `meal records simulated from our survey of ${meta.survey_responses} students` : `${meta.source} meal records`;
    const month = (iso) => P.parseDate(iso).toLocaleString("en-GB", { month: "short", year: "numeric", timeZone: "UTC" });
    $("p-lead").textContent = `Trained on ${source} (${month(meta.history[0])} – ${month(meta.history[1])}), then tested on the ` +
      `last ${cfg.test_weeks || 26} weeks, which the model never saw.`;
    const cur = rep.cook.find((r) => r.plan.startsWith("Kitchen"));
    const buf = rep.cook.find((r) => r.plan === "Forecast + buffer, tau = 0.6");
    setKpis($("p-kpis"), kpi("Average error", `${fmt(pm.test.MAE)} plates`, `${pm.test["WAPE %"].toFixed(1)}% of all plates`) +
      kpi("Error vs baseline", pct(pm.test.MAE / base - 1), "compared with a simple average") +
      (cur && buf ? kpi("Food wasted", pct(buf["plates wasted"] / cur["plates wasted"] - 1), "vs “last week + 10%”") : "") +
      (meta.staffing_F1 ? kpi("Serving-line F1", meta.staffing_F1.toFixed(2), meta.staffing_model) : ""));
    table($("p-reg"), ["Model", "CV MAE", "Train MAE", "Test MAE", "Test RMSE", "Test R²", "Test WAPE %", "Test bias"],
      rep.regression.map((r) => Object.assign([esc(r.model), fmt(r["CV MAE"], 1), fmt(r["train MAE"], 1), fmt(r["test MAE"], 1),
        fmt(r["test RMSE"], 1), r["test R2"].toFixed(3), r["test WAPE %"].toFixed(1), fmt(r["test bias"], 1)],
        { _class: r.model === pm.name ? "best" : "" })), [1, 2, 3, 4, 5, 6, 7]);
    const reg = [...rep.regression].sort((a, b) => a["test MAE"] - b["test MAE"]);
    chart("p-chart", {
      type: "bar",
      data: { labels: reg.map((r) => r.model), datasets: [{ data: reg.map((r) => r["test MAE"]), borderRadius: 5,
        backgroundColor: reg.map((r) => (r.model === pm.name ? "#2a78d6" : "#d3d2cb")) }] },
      options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => `${fmt(c.parsed.x, 1)} plates` } } },
        scales: { x: { grid, title: { display: true, text: "Test MAE (plates, lower is better)" } }, y: { grid: { display: false } } } },
    });
    const errRows = (rows, key) => rows.map((r) => [esc(cap1(String(r[key] || r["Unnamed: 0"]).replace(/_/g, " "))), fmt(r.MAE, 1), r["WAPE %"].toFixed(1), fmt(r.bias, 1)]);
    table($("p-meal"), ["Meal", "MAE", "WAPE %", "Bias"], errRows(rep.by_meal, "Unnamed: 0"), [1, 2, 3]);
    table($("p-phase"), ["Period", "MAE", "WAPE %", "Bias"], errRows(rep.by_phase, "Unnamed: 0"), [1, 2, 3]);
    $("p-cook-lead").innerHTML = `We cook the forecast plus a small buffer. With ₦${fmt(cfg.waste_cost)} per wasted plate and ` +
      `₦${fmt(cfg.shortage_cost)} per student not served, the best target is τ = <b>${meta.tau_default.toFixed(2)}</b>: ` +
      `fully serve about ${pct(meta.tau_default)} of meals. Coverage near that number means the buffer is about right.`;
    table($("p-cook"), ["Plan", "Plates wasted", "Plates short", "Meals short %", "Cost (₦)", "Coverage %"],
      rep.cook.map((r) => [esc(r.plan), fmt(r["plates wasted"]), fmt(r["plates short"]), r["meals with a shortage %"].toFixed(1),
        fmt(r["cost (naira)"]), r["coverage %"] === null || r["coverage %"] === undefined ? "–" : r["coverage %"].toFixed(1)]), [1, 2, 3, 4, 5]);
    table($("p-clf"), ["Model", "CV macro F1", "Train macro F1", "Test macro F1", "Best settings"],
      rep.classifier.map((r) => Object.assign([esc(r.model), r["CV macro F1"].toFixed(3), r["train macro F1"].toFixed(3),
        r["test macro F1"].toFixed(3), esc(r["best params"])], { _class: r.model === meta.staffing_model ? "best" : "" })), [1, 2, 3]);
    const rp = rep.staffing.report || {};
    table($("p-report"), ["Level", "Precision", "Recall", "F1", "Half hours"], cfg.levels.filter((l) => rp[l]).map((l) =>
      [`<span class="badge ${l}">${l}</span>`, rp[l].precision.toFixed(2), rp[l].recall.toFixed(2), rp[l]["f1-score"].toFixed(2), fmt(rp[l].support)]), [1, 2, 3, 4]);
  }

  // ------------------------------------------------------------------ data & survey
  function renderData() {
    const s = data.survey, rep = data.reports;
    if (s && s.responses) {
      $("d-lead").textContent = `${s.responses} students answered our survey. Their answers shape the simulated meal log the ` +
        `model learns from. The weather is real (Open-Meteo, Ilishan-Remo).`;
      const exam = s.exam || {}, examTotal = Object.values(exam).reduce((a, b) => a + b, 0);
      setKpis($("d-kpis"), kpi("Responses", String(s.responses)) + kpi("On the 2-meal plan", pct(s.two_meal_share)) +
        kpi("Paid lunches eaten", pct(s.two_meal_lunch_rate), "2-meal plan") +
        kpi("Eat less in exams", examTotal ? pct((exam["Less often"] || 0) / examTotal) : "–"));
      chart("d-days", { type: "bar",
        data: { labels: cfg.meals.map(cap1), datasets: [{ data: cfg.meals.map((m) => s.days[m]), backgroundColor: cfg.meals.map((m) => COLORS[m]), borderRadius: 6, maxBarThickness: 70 }] },
        options: { maintainAspectRatio: false, plugins: { legend: { display: false },
          tooltip: { callbacks: { label: (c) => `${c.parsed.y.toFixed(1)} days a week` } } },
          scales: { y: { min: 0, max: 7, grid }, x: { grid: { display: false } } } } });
      chart("d-weekend", { type: "bar",
        data: { labels: ["Saturday", "Sunday"], datasets: cfg.meals.map((m) => ({ label: cap1(m), backgroundColor: COLORS[m], borderRadius: 5,
          data: ["saturday", "sunday"].map((d) => s.weekend[d][m] * 100) })) },
        options: { maintainAspectRatio: false, plugins: { legend: { position: "top", align: "start" },
          tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(0)}%` } } },
          scales: { y: { min: 0, max: 100, grid, ticks: { callback: (v) => v + "%" } }, x: { grid: { display: false } } } } });
      const dish = Object.entries(s.dish_scores || {}).sort((a, b) => b[1] - a[1]);
      chart("d-dish", { type: "bar",
        data: { labels: dish.map(([k]) => cap1(k)), datasets: [{ data: dish.map(([, v]) => v), backgroundColor: "#2a78d6", borderRadius: 5 }] },
        options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false },
          tooltip: { callbacks: { label: (c) => `Score ${c.parsed.x.toFixed(2)}` } } },
          scales: { x: { grid, min: 0 }, y: { grid: { display: false } } } } });
      table($("d-changes"), ["Setting", "Our guess", "After survey"],
        s.changes.map(([a, b, c]) => [esc(a), b.toFixed(2), c === null ? "–" : c.toFixed(2)]), [1, 2]);
    }
    const a = rep.audit.audit || {}, c = rep.audit.cleaning || {};
    table($("d-audit"), ["Found in the raw log", "Count"], [["Rows", fmt(a.rows)], ["Duplicate rows", a.duplicate_rows],
      ["Spellings of the meal name", a.meal_spellings], ["Missing plate counts", a.missing_target],
      ["Negative plate counts", a.negative_target], ["Impossible temperatures", a.impossible_temperature]], [1]);
    table($("d-clean"), ["Cleaning step", "Rows"], Object.entries(c).map(([k, v]) => [esc(cap1(k.replace(/_/g, " "))), fmt(v)]), [1]);
    const raw = meta.repo.replace("github.com", "raw.githubusercontent.com") + "/main/";
    $("d-links").innerHTML = [
      [`Survey answers (${(s && s.responses) || 46} responses)`, raw + "data/survey/survey_responses.csv"],
      ["Raw meal log (messy)", raw + "data/raw/meal_log_raw.csv"],
      ["Cleaned meal log", raw + "data/processed/meal_log_clean.csv"],
      ["Arrivals per half hour", raw + "data/raw/slot_counts.csv"],
      ["Daily weather, Ilishan-Remo", raw + "data/external/weather_ilishan_remo.csv"],
      ["All data on GitHub", meta.repo + "/tree/main/data"],
      ["Colab notebook", meta.repo + "/blob/main/notebooks/babcock_meal_demand_colab.ipynb"],
    ].map(([t, u]) => `<li><a href="${u}" target="_blank" rel="noopener">${esc(t)}</a></li>`).join("");
  }

  // ------------------------------------------------------------------ about
  function renderAbout() {
    const pm = meta.plates_model;
    $("about").innerHTML = `
      <p>The Babcock cafeteria feeds thousands of students three times a day. Cook too much and food goes to waste. Cook too
      little and students go without. This planner predicts each meal and turns that into a cooking and staffing plan.</p>
      <h2 class="h3">How it works</h2>
      <ul>
        <li><b>Plates:</b> ${esc(pm.name)} predicts what share of students on a meal plan will turn up, then multiplies by the number on campus.</li>
        <li><b>Cooking:</b> the forecast plus a buffer, sized by the cost of waste against the cost of running out.</li>
        <li><b>Special diet:</b> students on the dietician's list × how often they usually come.</li>
        <li><b>Serving lines:</b> ${esc(meta.staffing_model || "a classifier")} rates each half hour as Low, Medium or High.</li>
      </ul>
      <h2 class="h3">Real vs simulated</h2>
      <p><b>Real:</b> our survey of ${meta.survey_responses || 0} students, the BUSA menu, the academic calendar and daily weather for Ilishan-Remo.<br>
      <b>Simulated:</b> the meal counts and arrival times, built from the survey answers. We couldn't get the cafeteria's own records.</p>
      <h2 class="h3">Limits</h2>
      <p>We won't know the real accuracy until we test on real meal counts. ${meta.survey_responses || 0} answers is a small survey.
      The number of lines per busy level is our assumption. It's a planning aid; the catering manager makes the call.</p>
      <p class="note">BU-CSC 325 group project. <a href="${meta.repo}" target="_blank" rel="noopener">Code and data on GitHub</a></p>`;
  }

  // ------------------------------------------------------------------ tabs
  const renderers = { plan: renderWeek, meal: renderMeal };
  function currentTab() { return (location.hash || "#plan").slice(1); }
  function renderCurrent() { (renderers[currentTab()] || (() => {}))(); }
  function playEnter(section) {
    if (reduceMotion) return;
    [...section.children].forEach((ch, i) => {
      ch.style.setProperty("--i", Math.min(i, 8));
      if (ch.classList.contains("kpis") || ch.classList.contains("steps"))
        [...ch.children].forEach((k, j) => k.style.setProperty("--i", Math.min(i + j, 12)));
    });
    section.classList.remove("enter");
    void section.offsetWidth;
    section.classList.add("enter");
    clearTimeout(section._t);
    section._t = setTimeout(() => section.classList.remove("enter"), 1500);
  }
  let shown = null;
  const visited = new Set();
  function show() {
    const t = TABS.includes(currentTab()) ? currentTab() : "plan";
    const changed = t !== shown;
    shown = t;
    document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== "tab-" + t));
    document.querySelectorAll("#tabs a").forEach((a) => {
      const on = a.dataset.tab === t;
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    if (t === "plan") renderWeek();
    if (t === "meal") renderMeal();
    if (!changed) return;
    const section = $("tab-" + t), link = document.querySelector(`#tabs a[data-tab="${t}"]`);
    playEnter(section);
    if (!visited.has(t)) { visited.add(t); replayCounts(section); replayCharts(section); }
    window.scrollTo(0, 0);
    if (link && link.scrollIntoView) link.scrollIntoView({ block: "nearest", inline: "nearest" });
    document.title = (t === "plan" ? "" : link.textContent.trim() + " · ") + "Babcock Cafeteria Planner";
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
  });
})();
