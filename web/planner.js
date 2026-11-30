/*
 * Babcock Cafeteria Planner: prediction engine.
 * Runs the trained models (exported by `python -m src.export_web` into data/model.json)
 * directly in the browser, reproducing src/planner.py step by step.
 */
(function (root) {
  "use strict";
  const DAY = 86400000;
  const DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

  // ---------------------------------------------------------------- helpers
  function pyRound(x, digits = 0) {             // Python/NumPy round: halves go to the even number
    const f = Math.pow(10, digits), v = x * f, r = Math.round(v);
    const isHalf = Math.abs(Math.abs(v - Math.trunc(v)) - 0.5) < 1e-9;
    return (isHalf ? (r % 2 === 0 ? r : r - Math.sign(v)) : r) / f;
  }
  const isMissing = (v) => v === null || v === undefined || (typeof v === "number" && Number.isNaN(v));
  function parseDate(s) {                       // "YYYY-MM-DD" -> UTC midnight Date
    if (s instanceof Date) return new Date(Date.UTC(s.getUTCFullYear(), s.getUTCMonth(), s.getUTCDate()));
    const [y, m, d] = String(s).slice(0, 10).split("-").map(Number);
    return new Date(Date.UTC(y, m - 1, d));
  }
  const iso = (d) => d.toISOString().slice(0, 10);
  const addDays = (d, n) => new Date(d.getTime() + n * DAY);
  const weekday = (d) => (d.getUTCDay() + 6) % 7;   // Monday = 0 ... Sunday = 6 (as in Python)

  // ---------------------------------------------------------------- calendar
  function sessionStart(d) {
    const year = d.getUTCMonth() >= 8 ? d.getUTCFullYear() : d.getUTCFullYear() - 1;
    const first = new Date(Date.UTC(year, 8, 1));
    const start = addDays(first, (7 - weekday(first)) % 7);
    return d >= start ? start : sessionStart(new Date(Date.UTC(year, 7, 31)));
  }
  const weekOfSession = (d) => Math.floor((d - sessionStart(d)) / DAY / 7);
  function academicPhase(d) {
    const w = weekOfSession(d);
    if (w === 0) return "orientation";
    if ((w >= 1 && w <= 12) || (w >= 19 && w <= 33)) return "lectures";
    if ((w >= 13 && w <= 15) || (w >= 34 && w <= 36)) return "exams";
    if (w >= 16 && w <= 18) return "mid_year_break";
    return "long_vacation";
  }
  function weekOfSemester(d) {
    const w = weekOfSession(d);
    if (w <= 15) return w;
    if (w >= 19 && w <= 36) return w - 18;
    return 0;
  }
  function easterSunday(y) {
    const a = y % 19, b = Math.floor(y / 100), c = y % 100, d = Math.floor(b / 4), e = b % 4;
    const f = Math.floor((b + 8) / 25), g = Math.floor((b - f + 1) / 3);
    const h = (19 * a + b - d - g + 15) % 30, i = Math.floor(c / 4), k = c % 4;
    const l = (32 + 2 * e + 2 * i - h - k) % 7, m = Math.floor((a + 11 * h + 22 * l) / 451);
    const n = h + l - 7 * m + 114;
    return new Date(Date.UTC(y, Math.floor(n / 31) - 1, (n % 31) + 1));
  }

  // ---------------------------------------------------------------- model maths
  function transform(prep, row) {
    const x = [];
    prep.num.cols.forEach((c, j) => {
      const v = isMissing(row[c]) ? prep.num.fill[j] : Number(row[c]);
      x.push((v - prep.num.mean[j]) / prep.num.scale[j]);
    });
    prep.bin.cols.forEach((c, j) => x.push(isMissing(row[c]) ? prep.bin.fill[j] : Number(row[c])));
    prep.cat.cols.forEach((c, j) => {
      const v = isMissing(row[c]) ? prep.cat.fill[j] : String(row[c]);
      prep.cat.categories[j].forEach((cat) => x.push(v === cat ? 1 : 0));   // unknown -> all zeros
    });
    return x;
  }
  function predictEstimator(est, x) {
    if (est.kind === "hgb") {
      let s = est.baseline;
      for (const t of est.trees) {
        let n = 0;
        while (!t.leaf[n]) {
          const v = x[t.f[n]];
          n = Number.isNaN(v) ? (t.m[n] ? t.l[n] : t.r[n]) : (v <= t.t[n] ? t.l[n] : t.r[n]);
        }
        s += t.v[n];
      }
      return s;
    }
    if (est.kind === "forest") {
      let s = 0;
      for (const t of est.trees) {
        let n = 0;
        while (t.l[n] !== -1) n = x[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
        s += t.v[n];
      }
      return s / est.trees.length;
    }
    if (est.kind === "linear") return est.coef.reduce((s, c, j) => s + c * x[j], est.intercept);
    throw new Error("Unknown model kind " + est.kind);
  }
  function softmaxProbs(model, x) {
    const z = model.coef.map((w, k) => w.reduce((s, c, j) => s + c * x[j], model.intercept[k]));
    const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), sum = e.reduce((a, b) => a + b, 0);
    return Object.fromEntries(model.classes.map((c, k) => [c, e[k] / sum]));
  }

  // ---------------------------------------------------------------- planner
  function create(data) {
    const cfg = data.config, reg = data.registry;
    const eid = new Set(data.calendar.eid);
    const buffer = Object.entries(data.buffer).map(([k, v]) => [Number(k), v]);

    function isPublicHoliday(d) {
      const y = d.getUTCFullYear(), e = easterSunday(y);
      const fixed = [[1, 1], [5, 1], [6, 12], [10, 1], [12, 25], [12, 26]].map(([m, dd]) => iso(new Date(Date.UTC(y, m - 1, dd))));
      fixed.push(iso(addDays(e, -2)), iso(addDays(e, 1)));
      return fixed.includes(iso(d)) || eid.has(iso(d));
    }
    const weekOfPrayer = (d) => data.calendar.week_of_prayer.includes(weekOfSession(d));
    function latest(table, session) {
      const keys = Object.keys(table).map(Number);
      if (table[session] !== undefined) return table[session];
      return session > Math.max(...keys) ? table[Math.max(...keys)] : table[Math.min(...keys)];
    }
    const inSession = (phase) => ["orientation", "lectures", "exams"].includes(phase);
    function registryStudents(d) {
      const phase = academicPhase(d), w = weekOfSession(d), session = sessionStart(d).getUTCFullYear();
      const base = reg.base * latest(reg.growth, session);
      if (reg.breaks[phase] !== undefined) return reg.breaks[phase];
      if (phase === "orientation") return Math.trunc(base * 0.92);
      if (phase === "exams" && (w === 15 || w === 36)) return Math.trunc(base * 0.85);
      return Math.trunc(base);
    }
    const threeMealShare = (d) => inSession(academicPhase(d)) ? latest(reg.three_meal_share, sessionStart(d).getUTCFullYear()) : 0.60;
    function specialDietStudents(d) {
      const phase = academicPhase(d);
      if (phase === "mid_year_break") return 20;
      if (phase === "long_vacation") return 40;
      if (reg.special_share !== null && reg.special_share !== undefined)
        return Math.max(pyRound(reg.special_share * registryStudents(d)), 1);
      return latest(reg.special_counts, sessionStart(d).getUTCFullYear());
    }

    function defaultConditions(dates, forecast) {
      const fc = forecast || {};
      return dates.map((s) => {
        const d = parseDate(s), f = fc[iso(d)];
        const n = data.normals[String(d.getUTCMonth() + 1)];
        return {
          date: iso(d), plan_students: registryStudents(d), three_meal_share: threeMealShare(d),
          special_diet_students: specialDietStudents(d),
          is_raining: f ? f.rain_mm >= cfg.rain_threshold_mm : false,
          temperature_c: pyRound(f ? f.temperature_c : n.temperature_c, 1),
          campus_event: false, public_holiday: isPublicHoliday(d),
          weather_source: f ? "forecast" : "typical for the month",
        };
      });
    }

    function pastValue(series, date, minus = 7) {   // values on or before date - 7 days
      const cutoff = iso(addDays(date, -minus));
      const past = (series || []).filter(([d]) => d <= cutoff).map(([, v]) => v);
      if (!past.length) return [NaN, NaN];
      const last4 = past.slice(-4);
      return [past[past.length - 1], last4.reduce((a, b) => a + b, 0) / last4.length];
    }

    function mealRows(conditions) {
      const rows = [];
      for (const c of conditions) {
        const d = parseDate(c.date), dow = weekday(d), dayName = DAY_NAMES[dow];
        for (const meal of cfg.meals) {
          const [main, special, category] = cfg.menu[meal][String(dow)];
          const [last, avg4] = pastValue(data.history.rates[`${meal}|${dayName}`], d);
          rows.push({
            date: iso(d), meal, main_dish: main, special_diet_dish: special, dish_category: category,
            plan_students: Number(c.plan_students), three_meal_share: Number(c.three_meal_share),
            special_diet_students: Number(c.special_diet_students), is_raining: c.is_raining ? 1 : 0,
            temperature_c: Number(c.temperature_c), campus_event: c.campus_event ? 1 : 0,
            public_holiday: c.public_holiday ? 1 : 0, day_of_week: dayName, academic_phase: academicPhase(d),
            week_of_semester: weekOfSemester(d), week_of_prayer: weekOfPrayer(d) ? 1 : 0,
            is_sabbath: dow === 5 ? 1 : 0, friday_vespers: dow === 4 && meal === "supper" ? 1 : 0,
            meal_day: dayName.slice(0, 3) + " " + meal, rate_last_week: last, rate_4wk_avg: avg4,
          });
        }
      }
      return rows;
    }

    function ratio(q) {
      let best = buffer[0];
      for (const b of buffer) if (Math.abs(b[0] - q) < Math.abs(best[0] - q)) best = b;
      return best;
    }

    function staffing(rows) {
      const sm = data.staffing_model;
      if (!sm) return null;
      const out = [];
      for (const r of rows) {
        for (const slot of cfg.slots[r.meal]) {
          const [lag] = pastValue(data.history.slot_rates[`${r.meal}|${r.day_of_week}|${slot}`], parseDate(r.date));
          const p = softmaxProbs(sm, transform(sm.prep, { ...r, slot, slot_rate_last_week: lag }));
          const level = Object.entries(p).reduce((a, b) => (b[1] > a[1] ? b : a))[0];
          out.push({ date: r.date, meal: r.meal, slot, busy_level: level, probabilities: p,
                     busy_score: (p.Medium || 0) + 2 * (p.High || 0), serving_lines: cfg.serving_lines[level] });
        }
      }
      return out;
    }

    function plan(conditions, tau) {
      const rows = mealRows(conditions), pm = data.plates_model;
      const [tauUsed, tauRatio] = ratio(tau);
      const lo = Math.min(ratio(0.1)[1], 1), hi = Math.max(ratio(0.9)[1], 1);
      const slots = staffing(rows);
      return rows.map((r) => {
        const cap = r.plan_students;
        const raw = predictEstimator(pm.estimator, transform(pm.prep, r)) * r[pm.population];
        const point = Math.min(Math.max(raw, 0), cap);
        const cookTotal = Math.ceil(Math.min(point * tauRatio, cap));
        const sdRate = data.special_diet_rates[`${r.meal}|${r.academic_phase}`];
        const sdExpected = sdRate === undefined ? 0 : sdRate * r.special_diet_students;
        const cookSpecial = Math.ceil(sdExpected * cfg.special_diet_buffer);
        const cookMain = pyRound(Math.max(cookTotal - sdExpected, 0));
        const mine = slots ? slots.filter((s) => s.date === r.date && s.meal === r.meal) : [];
        const peak = mine.length ? mine.reduce((a, b) => (b.busy_score > a.busy_score ? b : a)) : null;
        return {
          ...r, point, expected_plates: pyRound(point),
          likely_low: Math.floor(point * lo), likely_high: Math.ceil(Math.min(point * hi, cap)),
          cook_main_menu: cookMain, cook_special_diet: cookSpecial, cook_total: cookMain + cookSpecial,
          tau_used: tauUsed, slots: mine,
          peak_lines: mine.length ? Math.max(...mine.map((s) => s.serving_lines)) : null,
          busiest_slot: peak ? peak.slot : null,
        };
      });
    }

    return { plan, mealRows, staffing, defaultConditions, registryStudents, academicPhase, weekOfSemester,
             isPublicHoliday, parseDate, iso, addDays, weekday, DAY_NAMES };
  }

  async function fetchForecast(data, days = 16) {
    const c = data.config;
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${c.latitude}&longitude=${c.longitude}` +
      `&daily=precipitation_sum,temperature_2m_mean&timezone=Africa%2FLagos&forecast_days=${days}`;
    try {
      const r = await fetch(url);
      const j = await r.json();
      const out = {};
      j.daily.time.forEach((t, i) => {
        const rain = j.daily.precipitation_sum[i], temp = j.daily.temperature_2m_mean[i];
        if (rain !== null && temp !== null) out[t] = { rain_mm: rain, temperature_c: temp };
      });
      return out;
    } catch (e) {
      return null;
    }
  }

  const API = { create, fetchForecast, pyRound, academicPhase, weekOfSemester, sessionStart, easterSunday };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else root.Planner = API;
})(typeof window !== "undefined" ? window : this);
