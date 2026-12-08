const METHODS = [
  ["seasonal_median", "Log seasonal"],
  ["raw_seasonal", "Raw counts"],
  ["rolling_z", "Rolling z"],
  ["stl", "STL"],
  ["isolation_forest", "Isolation Forest"],
];

const METHOD_LABELS = {
  seasonal_median: "Seasonal median (log)",
  raw_seasonal: "Raw counts",
  rolling_z: "Rolling z-score",
  stl: "STL residual",
  isolation_forest: "Isolation Forest",
};

const YEARS = ["all", "2023", "2024", "2025"];
const CATEGORIES = ["all", "politics", "sports", "science", "disasters"];
const ROLES = ["all", "specific", "broad", "unlabeled"];

const state = {
  articles: [],
  category: "all",
  role: "all",
  query: "",
  article: "",
  method: "seasonal_median",
  year: "all",
  payload: null,
  selected: -1,
};

const svgNS = "http://www.w3.org/2000/svg";

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[character]));
}

function formatCount(value) {
  const number = Number(value) || 0;
  if (number >= 1e6) return `${(number / 1e6).toFixed(number >= 1e7 ? 0 : 1)}m`;
  if (number >= 1000) return `${(number / 1000).toFixed(number >= 10000 ? 0 : 1)}k`;
  return String(Math.round(number));
}

function formatFull(value) {
  return Math.round(Number(value) || 0).toLocaleString("en-US");
}

function inYear(iso, year) {
  return year === "all" || String(iso).startsWith(year);
}

function buttonRow(container, choices, current, onPick) {
  container.innerHTML = choices.map(([value, label]) => `
    <button type="button" data-value="${escapeHtml(value)}" aria-pressed="${value === current}">${escapeHtml(label)}</button>
  `).join("");
  container.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => onPick(button.dataset.value));
  });
}

function renderFilters() {
  buttonRow(
    document.getElementById("category-filters"),
    CATEGORIES.map((value) => [value, value]),
    state.category,
    (value) => {
      state.category = value;
      renderFilters();
      renderList();
    },
  );
  buttonRow(
    document.getElementById("role-filters"),
    ROLES.map((value) => [value, value]),
    state.role,
    (value) => {
      state.role = value;
      renderFilters();
      renderList();
    },
  );
  buttonRow(
    document.getElementById("years"),
    YEARS.map((value) => [value, value === "all" ? "All years" : value]),
    state.year,
    (value) => {
      state.year = value;
      renderFilters();
      draw();
    },
  );
  buttonRow(
    document.getElementById("methods"),
    METHODS,
    state.method,
    (value) => {
      state.method = value;
      renderFilters();
      if (state.article) loadArticle(state.article);
    },
  );
}

function filteredArticles() {
  const query = state.query.trim().toLowerCase();
  return state.articles.filter((article) => {
    if (state.category !== "all" && article.category !== state.category) return false;
    if (state.role !== "all" && article.role !== state.role) return false;
    if (query && !article.article.toLowerCase().includes(query)) return false;
    return true;
  });
}

function renderList() {
  const rows = filteredArticles().slice(0, 80);
  const total = filteredArticles().length;
  document.getElementById("list-count").textContent = `${total.toLocaleString("en-US")} article${total === 1 ? "" : "s"}`;
  document.getElementById("results").innerHTML = rows.map((article) => `
    <button type="button" role="option" data-article="${escapeHtml(article.article)}" aria-selected="${article.article === state.article}">
      ${escapeHtml(article.article)}
      <small>${escapeHtml(article.category)} · ${escapeHtml(article.role)}</small>
    </button>
  `).join("");
  document.querySelectorAll("#results button").forEach((button) => {
    button.addEventListener("click", () => loadArticle(button.dataset.article));
  });
}

function renderPins(pins) {
  const holder = document.getElementById("pins");
  if (!pins || !pins.length) {
    holder.innerHTML = "";
    return;
  }
  holder.innerHTML = pins.map((article) => `
    <button type="button" data-article="${escapeHtml(article)}">${escapeHtml(article)}</button>
  `).join("");
  holder.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => loadArticle(button.dataset.article));
  });
}

function renderOverview(overview) {
  const metrics = overview.metrics;
  const sizes = overview.category_sizes || {};
  const sizeLine = ["politics", "sports", "science", "disasters"]
    .map((category) => `${category} ${sizes[category] || 0}`)
    .join(" · ");
  let table = "";
  let footnote = "Precision counts spikes on labeled articles. Recall counts event dates those spikes cover. F1 is their harmonic mean, inside two days.";
  if (metrics && metrics.methods) {
    const order = ["seasonal_median", "raw_seasonal", "rolling_z", "stl", "isolation_forest"];
    const body = order.filter((method) => metrics.methods[method]).map((method) => {
      const overall = metrics.methods[method].overall;
      return `<tr class="${method === "seasonal_median" ? "ours" : ""}">
        <td>${escapeHtml(METHOD_LABELS[method] || method)}</td>
        <td>${overall.spikes.toLocaleString("en-US")}</td>
        <td>${overall.spikes_on_labeled_articles.toLocaleString("en-US")}</td>
        <td>${overall.precision.toFixed(3)}</td>
        <td>${overall.recall.toFixed(3)}</td>
        <td>${overall.f1.toFixed(3)}</td>
      </tr>`;
    }).join("");
    const ours = metrics.methods.seasonal_median;
    const strong = ours ? ours.strong_labels : null;
    table = `<div class="table-wrap"><table>
      <thead><tr><th>Method</th><th>Spikes</th><th>On labeled pages</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>${body}</tbody>
    </table></div>`;
    if (strong) {
      footnote += ` On the strong-label slice the log detector’s F1 is ${strong.f1.toFixed(3)}.`;
    }
    if (metrics.chosen_threshold != null) {
      footnote += ` Operating threshold ${metrics.chosen_threshold}, chosen for the highest F1.`;
    }
  } else {
    footnote = "Corpus scores appear here after the detector has been run on the downloaded page views.";
  }
  document.getElementById("overview").innerHTML = `
    <dl class="stats">
      <div><dt>Articles</dt><dd>${Number(overview.study_articles || 0).toLocaleString("en-US")}</dd></div>
      <div><dt>Linked by the portal</dt><dd>${Number(overview.labeled_articles || 0).toLocaleString("en-US")}</dd></div>
      <div><dt>Specific labels</dt><dd>${Number(overview.specific_articles || 0).toLocaleString("en-US")}</dd></div>
      <div><dt>In the main score</dt><dd>${Number(overview.main_score_rows || 0).toLocaleString("en-US")}</dd></div>
    </dl>
    <p class="footnote">${escapeHtml(sizeLine)}</p>
    ${table}
    <p class="footnote">${escapeHtml(footnote)}</p>
  `;
  renderPins(overview.pins || []);
}

function visibleSlice() {
  const payload = state.payload;
  if (!payload) return { points: [], spikes: [], events: [] };
  return {
    points: payload.points.filter((point) => inYear(point.date, state.year)),
    spikes: payload.spikes.filter((spike) => inYear(spike.peak_date, state.year)),
    events: payload.events.filter((event) => inYear(event.date, state.year)),
  };
}

function add(parent, name, attributes) {
  const node = document.createElementNS(svgNS, name);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  parent.appendChild(node);
  return node;
}

function draw() {
  const svg = document.getElementById("chart");
  const empty = document.getElementById("chart-empty");
  const legend = document.getElementById("legend");
  const tooltip = document.getElementById("tooltip");
  tooltip.hidden = true;
  const slice = visibleSlice();
  if (!state.payload || !slice.points.length) {
    svg.hidden = true;
    svg.innerHTML = "";
    legend.hidden = true;
    empty.hidden = false;
    empty.textContent = state.payload
      ? "No scored days in this range."
      : "Pick an article on the left. The line, the baseline, and the portal dates share one axis.";
    renderSpikes([]);
    return;
  }
  empty.hidden = true;
  svg.hidden = false;
  legend.hidden = false;
  const totalSpikes = state.payload.spikes.length;
  const shownSpikes = slice.spikes.length;
  document.getElementById("status").textContent = state.year === "all"
    ? `${totalSpikes} spike${totalSpikes === 1 ? "" : "s"} · threshold ${state.payload.threshold_label}`
    : `${shownSpikes} in ${state.year} · ${totalSpikes} in the full series · threshold ${state.payload.threshold_label}`;
  document.getElementById("baseline-name").textContent = state.payload.baseline_kind || "Baseline";
  svg.innerHTML = "";

  const width = 960;
  const height = 420;
  const left = 58;
  const right = 18;
  const top = 18;
  const bottom = 46;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const t0 = state.year === "all"
    ? Date.parse(`${slice.points[0].date}T00:00:00Z`)
    : Date.parse(`${state.year}-01-01T00:00:00Z`);
  const t1 = state.year === "all"
    ? Date.parse(`${slice.points[slice.points.length - 1].date}T00:00:00Z`)
    : Date.parse(`${state.year}-12-31T00:00:00Z`);
  const span = Math.max(t1 - t0, 1);
  const xOf = (iso) => left + ((Date.parse(`${iso}T00:00:00Z`) - t0) / span) * plotWidth;
  const values = slice.points.flatMap((point) => [point.views, point.seasonal_median || 0]);
  const max = Math.max(1, ...values);
  const yOf = (value) => top + plotHeight - (Number(value) / max) * plotHeight;

  for (let tick = 0; tick <= 4; tick += 1) {
    const value = (max * tick) / 4;
    const y = yOf(value);
    add(svg, "line", { x1: left, x2: width - right, y1: y, y2: y, stroke: "#e4dccc", "stroke-width": 1 });
    add(svg, "text", {
      x: left - 8,
      y: y + 4,
      "text-anchor": "end",
      fill: "#6d665c",
      "font-size": 11,
      "font-family": "IBM Plex Mono, ui-monospace, monospace",
    }).textContent = formatCount(value);
  }

  const labelDates = axisLabels(slice.points, state.year);
  labelDates.forEach((iso) => {
    const x = xOf(iso);
    add(svg, "text", {
      x,
      y: height - 16,
      "text-anchor": "middle",
      fill: "#6d665c",
      "font-size": 11,
      "font-family": "IBM Plex Mono, ui-monospace, monospace",
    }).textContent = axisText(iso, state.year);
  });

  const clampX = (value) => Math.min(left + plotWidth, Math.max(left, value));
  slice.spikes.forEach((spike, index) => {
    const rawStart = xOf(spike.start_date);
    const rawEnd = xOf(spike.end_date);
    if (rawEnd < left || rawStart > left + plotWidth) return;
    const x1 = clampX(rawStart);
    const x2 = clampX(Math.max(rawEnd, rawStart + 4));
    add(svg, "rect", {
      x: x1,
      y: top,
      width: Math.max(x2 - x1, 4),
      height: plotHeight,
      fill: index === state.selected ? "rgba(142, 44, 41, 0.22)" : "rgba(142, 44, 41, 0.12)",
    });
  });

  const baseline = slice.points.filter((point) => point.seasonal_median != null);
  if (baseline.length) {
    add(svg, "polyline", {
      fill: "none",
      stroke: "#1c6a65",
      "stroke-width": 1.5,
      "stroke-dasharray": "4 4",
      points: baseline.map((point) => `${xOf(point.date)},${yOf(point.seasonal_median)}`).join(" "),
    });
  }
  add(svg, "polyline", {
    fill: "none",
    stroke: "#1b1914",
    "stroke-width": 1.6,
    points: slice.points.map((point) => `${xOf(point.date)},${yOf(point.views)}`).join(" "),
  });

  const eventDates = [...new Set(slice.events.map((event) => event.date))];
  eventDates.forEach((iso) => {
    const x = xOf(iso);
    add(svg, "line", {
      x1: x,
      x2: x,
      y1: top + plotHeight - 10,
      y2: top + plotHeight,
      stroke: "#1b1914",
      "stroke-width": 1.4,
    });
  });

  const overlay = add(svg, "rect", {
    x: left,
    y: top,
    width: plotWidth,
    height: plotHeight,
    fill: "transparent",
  });
  overlay.addEventListener("mousemove", (event) => showTooltip(event, slice, xOf, yOf));
  overlay.addEventListener("mouseleave", () => { tooltip.hidden = true; });
  overlay.addEventListener("click", (event) => selectAt(event, slice, xOf));
  renderSpikes(slice.spikes);
}

function axisLabels(points, year) {
  const seen = new Set();
  const labels = [];
  points.forEach((point) => {
    const key = year === "all" ? point.date.slice(0, 7) : point.date.slice(0, 7);
    const month = Number(point.date.slice(5, 7));
    const keep = year === "all" ? month === 1 || month === 7 : true;
    if (keep && !seen.has(key)) {
      seen.add(key);
      labels.push(point.date);
    }
  });
  if (year !== "all") {
    return labels.filter((_, index) => index % 2 === 0);
  }
  return labels;
}

function axisText(iso, year) {
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const month = months[Number(iso.slice(5, 7)) - 1];
  if (year === "all") return `${month} ${iso.slice(2, 4)}`;
  return month;
}

function showTooltip(event, slice, xOf, yOf) {
  const svg = document.getElementById("chart");
  const cursor = svgPoint(svg, event);
  let nearest = slice.points[0];
  let best = Infinity;
  slice.points.forEach((point) => {
    const distance = Math.abs(xOf(point.date) - cursor.x);
    if (distance < best) {
      best = distance;
      nearest = point;
    }
  });
  const events = slice.events.filter((item) => item.date === nearest.date);
  const sentence = events.find((item) => item.link_role === "context") || events[0];
  const tooltip = document.getElementById("tooltip");
  const fold = nearest.fold == null ? "" : `<br>${nearest.fold}× baseline`;
  const extra = sentence ? `<br>${escapeHtml(sentence.text.slice(0, 140))}` : "";
  tooltip.innerHTML = `${nearest.date}<br>${formatFull(nearest.views)} views<br>score ${Number(nearest.score).toFixed(2)}${fold}${extra}`;
  const frame = svg.parentElement.getBoundingClientRect();
  const host = svg.getBoundingClientRect();
  tooltip.hidden = false;
  tooltip.style.left = `${Math.min(host.left - frame.left + event.clientX - host.left + 12, frame.width - 220)}px`;
  tooltip.style.top = `${Math.max(8, event.clientY - frame.top - 56)}px`;
  yOf(nearest.views);
}

function selectAt(event, slice, xOf) {
  const cursor = svgPoint(document.getElementById("chart"), event);
  const iso = nearestDate(slice.points, cursor.x, xOf);
  const index = slice.spikes.findIndex((spike) => spike.start_date <= iso && iso <= spike.end_date);
  if (index >= 0) {
    state.selected = index;
    draw();
  }
}

function nearestDate(points, x, xOf) {
  let nearest = points[0].date;
  let best = Infinity;
  points.forEach((point) => {
    const distance = Math.abs(xOf(point.date) - x);
    if (distance < best) {
      best = distance;
      nearest = point.date;
    }
  });
  return nearest;
}

function svgPoint(svg, event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  return point.matrixTransform(svg.getScreenCTM().inverse());
}

function renderSpikes(spikes) {
  const holder = document.getElementById("spikes");
  if (!spikes.length) {
    holder.innerHTML = `<p class="empty">${state.payload ? "No spike in this range." : "Spikes show up here."}</p>`;
    renderDetail(null);
    return;
  }
  if (state.selected >= spikes.length) state.selected = 0;
  holder.innerHTML = spikes.map((spike, index) => `
    <button type="button" class="spike-row" data-index="${index}" aria-pressed="${index === state.selected}">
      <strong>${escapeHtml(spike.spike_type)} spike</strong>
      <small>${escapeHtml(spike.start_date)} to ${escapeHtml(spike.end_date)} · peak ${formatFull(spike.peak_views)} · score ${Number(spike.score).toFixed(2)}${spike.peak_fold ? ` · ${spike.peak_fold}×` : ""}</small>
    </button>
  `).join("");
  holder.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      state.selected = Number(button.dataset.index);
      draw();
    });
  });
  renderDetail(spikes[state.selected]);
}

function renderDetail(spike) {
  const holder = document.getElementById("detail");
  if (!spike) {
    holder.innerHTML = `<p class="empty">Select a spike to read the portal sentence next to it.</p>`;
    return;
  }
  const events = (state.payload.events || []).filter((event) => {
    const start = shiftDays(spike.start_date, -2);
    const end = shiftDays(spike.end_date, 2);
    return event.date >= start && event.date <= end;
  });
  const sentences = [];
  const seen = new Set();
  events.forEach((event) => {
    const key = `${event.date}|${event.text}`;
    if (seen.has(key)) return;
    seen.add(key);
    if (event.link_role === "direct" && events.some((other) => other.date === event.date && other.link_role === "context")) return;
    sentences.push(event);
  });
  const body = sentences.length
    ? sentences.map((event) => `<p class="sentence">${escapeHtml(event.text)}</p><p>${escapeHtml(event.date)} · ${escapeHtml(event.section || event.role)}</p>`).join("")
    : `<p class="empty">No Current Events entry falls within two days of this spike.</p>`;
  const ranked = (state.payload.explanations || []).filter((row) => row.peak_date === spike.peak_date).slice(0, 3);
  const explanation = ranked.length
    ? `<h3>Portal sentences</h3>` + ranked.map((row) => `<p class="sentence">${escapeHtml(row.event_text)}</p><p>${escapeHtml(row.event_date)} · matched label ${escapeHtml(row.matched_label)}</p>`).join("")
    : "";
  holder.innerHTML = `
    <p><strong>${escapeHtml(spike.start_date)}</strong> to <strong>${escapeHtml(spike.end_date)}</strong></p>
    <p>Peak ${formatFull(spike.peak_views)} views on ${escapeHtml(spike.peak_date)}. ${spike.peak_fold ? `${spike.peak_fold}× the seasonal level. ` : ""}Score ${Number(spike.score).toFixed(2)}. ${spike.days} flagged day${Number(spike.days) === 1 ? "" : "s"}.</p>
    ${body}
    ${explanation}
  `;
}

function shiftDays(iso, amount) {
  const day = new Date(`${iso}T00:00:00Z`);
  day.setUTCDate(day.getUTCDate() + amount);
  return day.toISOString().slice(0, 10);
}

function showArticleHeader(payload) {
  document.getElementById("eyebrow").textContent = payload.category ? payload.category : "Article";
  document.getElementById("article-title").textContent = payload.article;
  const bits = [payload.role, payload.source].filter(Boolean);
  document.getElementById("article-meta").textContent = bits.join(" · ");
  const link = document.getElementById("wiki-link");
  link.hidden = false;
  link.href = payload.wikipedia;
  document.getElementById("method-note").textContent = payload.note || "";
  document.getElementById("status").textContent = `${payload.spikes.length} spike${payload.spikes.length === 1 ? "" : "s"} · threshold ${payload.threshold_label}`;
}

async function loadArticle(article) {
  state.article = article;
  state.selected = 0;
  renderList();
  document.getElementById("status").textContent = "Scoring…";
  document.getElementById("article-title").textContent = article;
  try {
    const response = await fetch(`/api/detect?article=${encodeURIComponent(article)}&method=${encodeURIComponent(state.method)}`);
    const payload = await response.json();
    if (payload.error) {
      state.payload = null;
      document.getElementById("status").textContent = payload.error;
      document.getElementById("chart").hidden = true;
      document.getElementById("chart").innerHTML = "";
      document.getElementById("chart-empty").hidden = false;
      document.getElementById("chart-empty").textContent = payload.error;
      document.getElementById("legend").hidden = true;
      document.getElementById("spikes").innerHTML = "";
      document.getElementById("detail").innerHTML = "";
      document.getElementById("method-note").textContent = "";
      return;
    }
    state.payload = payload;
    showArticleHeader(payload);
    draw();
  } catch (error) {
    state.payload = null;
    document.getElementById("status").textContent = "The request failed.";
    document.getElementById("chart").hidden = true;
    document.getElementById("legend").hidden = true;
  }
}

async function boot() {
  renderFilters();
  const [articles, overview] = await Promise.all([
    fetch("/api/articles").then((response) => response.json()),
    fetch("/api/overview").then((response) => response.json()),
  ]);
  state.articles = articles.articles || [];
  renderOverview(overview);
  renderList();
  document.getElementById("query").addEventListener("input", (event) => {
    state.query = event.target.value;
    renderList();
  });
}

boot();
