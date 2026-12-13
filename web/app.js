"use strict";

const icons = {
  plus: "M5 12h14M12 5v14",
  wave: "M2 12h5l3-9 4 18 3-9h5",
  compass: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M16 8l-2.4 5.6L8 16l2.4-5.6Z",
  bars: "M4 20v-8h3v8z M11 20V4h3v16z M18 20V8h3v12z",
  bookmark: "M6 3h12a1 1 0 0 1 1 1v17l-7-4-7 4V4a1 1 0 0 1 1-1Z",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6",
  right: "m9 6 6 6-6 6", left: "m15 6-6 6 6 6", down: "m6 9 6 6 6-6",
  sliders: "M3 7h5m4 0h9M3 17h10m4 0h4 M12 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0 M17 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
  link: "m10 14 4-4 M9 8 7 8a5 5 0 0 0 0 10h4a5 5 0 0 0 5-5 M15 16h2a5 5 0 0 0 0-10h-4a5 5 0 0 0-5 5",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M12 11v5M12 7.7v.2",
  arrow: "M4 12h16m-6-6 6 6-6 6", out: "M5 19 19 5M6 5h13v13",
  close: "M6 6l12 12M6 18 18 6", rise: "m3 16 6-6 4 4 8-9M14 5h7v7",
  stars: "M10 4c1 6 2 7 8 8-6 1-7 2-8 8-1-6-2-7-8-8 6-1 7-2 8-8ZM19 2v6m-3-3h6m-2 11v5m-2.5-2.5h5",
  news: "M6 19V4h15v15a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8h3M10 8h7M10 12h7M10 16h4",
  check: "m4 12 5 5L20 6", calendar: "M4 5h16v16H4zM8 3v4m8-4v4M4 10h16",
};
function icon(name) {
  return `<svg aria-hidden="true" class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
}
document.querySelectorAll("[data-icon]").forEach(i => i.outerHTML = icon(i.dataset.icon));
const names = {
  context_boost: "Context Boost", peak_boost: "Peak Boost", local_boost: "Local Boost", event_cnn: "Event CNN",
  seasonal_median: "Weekday median", event_logistic: "Event classifier",
  ewma_seasonal: "Smoothed weekday", ridge_forecast: "Ridge forecast",
  raw_seasonal: "Raw counts", rolling_z: "Rolling z-score", stl: "STL",
  isolation_forest: "Isolation Forest", neural: "Neural forecast",
};
const escape = s => String(s ?? "").replace(/[&<>"']/g, ch => "&#" + ch.charCodeAt(0) + ";");
const defaultArticle = "Chandrayaan-3";
const endpoint = (path, params) => "/api/" + path + "?" + new URLSearchParams(params);
const dialog = el("dialog");
const chart = new TrafficChart(index => selectPeak(index), chartChanged);
const state = { mode: "spikes", view: "explore", overview: null, articles: [], data: null, evidence: null, page: 1 };
let requestId = 0, evidenceId = 0, searchId = 0, toastTimer;
const currentPeak = () => state.data?.spikes[chart.selected];
const defaultMethod = () => state.overview.available[0];
const setName = split => ({train:"Training", test:"Test", validation:"Validation", control:"Control"})[split] || "Outside the study";
const compactTopic = topic => ({
  "Science and technology": "Science & technology", "Business and economy": "Business & economy",
  "Arts and culture": "Arts & culture", "Disasters and accidents": "Disasters & accidents",
  "Politics and elections": "Politics & elections",
})[topic] || topic || "Wikipedia article";

async function api(path, params = {}, options) {
  const res = await fetch(endpoint(path, params), options);
  const payload = await res.json();
  if (!res.ok || payload.error) throw Error(payload.error || "Could not load the data.");
  return payload;
}
function toast(text) {
  el("toast").textContent = text;
  el("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el("toast").hidden = true, 3300);
}
function modal(title, html) {
  el("dialog-title").textContent = title;
  el("content").innerHTML = html;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
function showNotice(message, error = false) {
  el("notice").hidden = !message;
  el("notice").innerHTML = escape(message) + (error ? ' <button class="text" id="recover">Open an example</button>' : "");
  if (error) el("recover").onclick = () => openArticle(defaultArticle);
}

function show(view) {
  state.view = view;
  for (const id of ["explore", "discover", "saved", "models"]) el(id).hidden = id !== view;
  document.querySelectorAll(".top [data-view]").forEach(b => {
    if (b.dataset.view === view) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  document.title = (view === "explore" ? state.data?.article || "Explorer" : view[0].toUpperCase() + view.slice(1)) + " · WikiPulse";
  showNotice("");
  closeSearch();
  dialog.close();
}

function record(push) {
  const p = new URLSearchParams();
  if (state.view === "explore" && state.data) {
    p.set("article", state.data.article);
    p.set("method", state.data.method);
    if (state.data.method === "context_boost") p.set("profile", state.data.profile);
    if (chart.peer) p.set("compare", chart.peer.article);
    if (currentPeak()) p.set("peak", currentPeak().peak_date);
    p.set("days", chart.length);
    p.set("start", chart.start);
    if (chart.scale) p.set("log", "1");
  } else {
    p.set("view", state.view);
    if (state.view === "discover") {
      for (const [k,v] of Object.entries(filters())) if (v) p.set(k, v);
    }
  }
  history[push ? "pushState" : "replaceState"](null, "", "?" + p);
}

async function openArticle(article, config = {}) {
  const id = ++requestId;
  ++evidenceId;
  closeSearch();
  dialog.close();
  const method = state.overview.available.includes(config.method) ? config.method : defaultMethod();
  const previous = state.data;
  showNotice("Loading " + article + "…");
  el("main").setAttribute("aria-busy", "true");
  try {
    const profile = method === "context_boost" && ["focused","broad"].includes(config.profile) ? config.profile : "balanced";
    const data = await api("detect", { article, method, profile });
    if (id !== requestId) return;
    state.data = data;
    const keep = chart.peer?.article === config.compare && config.compare !== article;
    setPeer(keep ? chart.peer : null);
    el("sensitivity").hidden = method !== "context_boost";
    el("profile").value = profile;
    show("explore");
    el("method").value = method;
    el("title").innerHTML = escape(data.article) + icon("out");
    el("title").href = data.wikipedia;
    el("topic").textContent = compactTopic(data.category);
    let index = data.spikes.findIndex(s => s.peak_date === config.peak);
    if (index < 0 && data.spikes.length) {
      index = data.spikes.reduce((j,s,i,a) => s.peak_views > a[j].peak_views ? i : j, 0);
    }
    if (config.nearby && data.spikes.length && config.peak) {
      const distance = s => Math.abs(offset(s.peak_date) - offset(config.peak));
      index = data.spikes.reduce((best,s,i,a) => distance(s) < distance(a[best]) ? i : best, 0);
    }
    const days = [30,90,365,366,DAYS].includes(Number(config.days)) ? Number(config.days) : data.spikes.length ? 90 : DAYS;
    const start = config.start != null && Number.isInteger(+config.start) ? +config.start : null;
    chart.setData(data, index, days, start, config.log === "1");
    renderPeak();
    if (config.nearby && currentPeak()?.peak_date !== config.peak) {
      toast("No peak marked on " + dateText(config.peak) + ". The chart shows the surrounding days.");
    }
    examples();
    if (!config.restore) record(config.push !== false);
    if (config.compare && !keep) loadPeer(config.compare);
    if (previous?.article !== data.article) window.scrollTo(0,0);
  } catch (err) {
    if (id !== requestId) return;
    showNotice(err.message, true);
    if (previous && state.view === "explore") { el("method").value = previous.method; el("profile").value = previous.profile; renderPeak(); }
  } finally {
    if (id === requestId) el("main").removeAttribute("aria-busy");
  }
}

function navigate(view, push = true) {
  if (!state.overview?.available) return;
  ++requestId;
  el("main").removeAttribute("aria-busy");
  if (view === "explore" && !state.data) return openArticle(defaultArticle, { push });
  show(view);
  if (view === "discover") discovery();
  if (view === "saved") savedView();
  if (view === "models") models();
  if (view === "explore") { chart.draw(); renderPeak(); }
  if (push) record(true);
  window.scrollTo(0,0);
}
function route() {
  const params = Object.fromEntries(new URLSearchParams(location.search));
  if (["saved","models","discover"].includes(params.view)) {
    if (params.view === "discover") {
      setFilters(params);
      state.page = clamp(parseInt(params.page, 10) || 1, 1, 99999);
    }
    navigate(params.view, false);
  } else openArticle(params.article || defaultArticle, { ...params, restore: true });
}
function inWindow(peak) {
  const i = offset(peak.peak_date) - chart.start;
  return i >= 0 && i < chart.length;
}

function chartChanged() {
  if (currentPeak() && !inWindow(currentPeak())) {
    const visible = state.data.spikes.filter(inWindow);
    if (visible.length) {
      const strongest = visible.reduce((a,b) => a.peak_views >= b.peak_views ? a : b);
      chart.selected = state.data.spikes.indexOf(strongest);
      chart.draw();
      renderPeak();
    }
  }
  updateFocusNotice();
  record(false);
}
function updateFocusNotice() {
  const outside = currentPeak() && !inWindow(currentPeak());
  el("return-peak").hidden = !outside;
}
el("return-peak").onclick = () => {chart.focus(); chartChanged();};

function selectPeak(index) {
  if (!state.data?.spikes[index]) return;
  dialog.close();
  chart.selected = index;
  const day = offset(currentPeak().peak_date);
  if (day < chart.start || day >= chart.start + chart.length) chart.focus();
  else chart.draw();
  renderPeak();
  record(false);
}

function renderPeak() {
  const id = ++evidenceId;
  state.evidence = null;
  const total = state.data.spikes.length, peak = currentPeak();
  updateFocusNotice();
  el("previous").disabled = chart.selected <= 0;
  el("next").disabled = chart.selected >= total-1;
  el("position").textContent = total ? (chart.selected + 1) + " of " + total : "0 of 0";
  el("position").disabled = el("all-peaks").disabled = el("save").disabled = !total;
  updateSaved();
  if (!peak) {
    el("stats").innerHTML = '<h3>No spikes detected</h3>';
    el("evidence").innerHTML = `<p>This model found no qualifying peaks in the archive. The chart still shows all observed days.</p>
      <button class="primary" id="alternative">Try ${state.data.method === "seasonal_median" ? "rolling z-score" : "weekday median"} ${icon("arrow")}</button>`;
    el("alternative").onclick = () => openArticle(state.data.article, {method:state.data.method === "seasonal_median" ? "rolling_z" : "seasonal_median"});
    return;
  }
  const baseline = chart.points[offset(peak.peak_date)]?.seasonal_median;
  el("stats").innerHTML = `
    <button id="center" title="Center chart on this date">${dateText(peak.peak_date,"long")}</button>
    <div class="stat-line"><strong>${count(peak.peak_views)}</strong><span>views</span>
    ${peak.peak_fold == null ? "" : `<b class="ratio">${peak.peak_fold > 1 ? icon("rise") : ""}${lift(peak.peak_fold)}</b>`}</div>
    <div class="reference">${baseline == null ? "Too little history for a baseline" : "Baseline of " + count(baseline) + " views"}
    ${peak.start_date === peak.end_date ? "" : " · " + dateText(peak.start_date,"tick") + "–" + dateText(peak.end_date,"tick")}</div>`;
  el("center").onclick = () => { chart.focus(90); chartChanged(); };
  el("evidence").innerHTML = '<p class="muted" role="status">Finding related reports…</p>';
  api("evidence", requestParams()).then(bundle => {
    if (id !== evidenceId) return;
    state.evidence = bundle;
    renderEvidence(bundle);
  }).catch(() => {
    if (id !== evidenceId) return;
    el("evidence").innerHTML = '<button class="text" id="retry">Could not load evidence. Try again</button>';
    el("retry").onclick = renderPeak;
  });
}

function requestParams() {
  return {article:state.data.article, method:state.data.method, profile:state.data.profile, peak_date:currentPeak().peak_date};
}
function sourceLinks(row) {
  const links = [{url:row.portal, name:"Current Events"}, ...row.urls];
  return links.map(link => `<a href="${escape(link.url)}" target="_blank" rel="noopener noreferrer">${escape(link.name)}${icon("out")}</a>`).join("");
}
function sourceType(row) {
  return {direct:"Article link", topic:"Topic link", mention:"Text match"}[row.kind];
}
function renderEvidence(bundle) {
  const lead = bundle.sources[0], slot = el("evidence");
  const f = bundle.facts;
  const repeat = f.same_date_other_years.filter(x => x.views >= f.views/2);
  const annual = f.fold >= 3 && repeat.length === 2 ?
    `<p class="annual">Views on ${dateText(f.date,"tick")} also reached ${count(repeat[0].views)} in ${repeat[0].date.slice(0,4)} and ${count(repeat[1].views)} in ${repeat[1].date.slice(0,4)}. Consider a recurring pattern.</p>` : "";
  const title = annual + `<h3>${icon("news")}Nearby reporting</h3>`;
  if (!lead) {
    const day = new Date(currentPeak().peak_date);
    const stamp = day.getUTCFullYear()+"_"+day.toLocaleString("en-US",{timeZone:"UTC",month:"long"})+"_"+day.getUTCDate();
    slot.innerHTML = title + `<p>No related report was found within two days of this peak. The archive cannot establish its cause.</p>
      <a class="text" href="https://en.wikipedia.org/wiki/Portal:Current_events/${stamp}" target="_blank" rel="noreferrer">Browse that day's events ${icon("out")}</a>
      <button id="compare" class="primary">Inspect the numbers ${icon("arrow")}</button>`;
    el("compare").onclick = () => insightDialog(false);
    return;
  }
  slot.innerHTML = title + `<p class="report">${escape(lead.text)}</p>
    <div class="evidence-date">${dateText(lead.date)}<span>·</span>${lead.offset ? Math.abs(lead.offset) + (Math.abs(lead.offset) === 1 ? " day " : " days ") + (lead.offset < 0 ? "before" : "after") : "Peak day"}<span>·</span>${sourceType(lead)}</div>
    <div class="citations">${sourceLinks(lead)}</div>
    <div class="evidence-actions">
      <button class="primary" id="ask">${icon("stars")}Ask about this spike${icon("arrow")}</button>
      <button class="text evidence-link" id="sources">View evidence${icon("right")}</button>
    </div>`;
  el("ask").onclick = () => insightDialog(true);
  el("sources").onclick = () => insightDialog(false);
}

function insightDialog(ask) {
  const {facts:f, sources, related, comparison_sources:otherSources} = state.evidence;
  const reports = [...sources, ...otherSources];
  const previous = f.largest_other_detected_peak;
  const facts = `<div class="day-stats">${[["Day before",f.day_before],["Peak day",f.views],["Day after",f.day_after]].map(
    ([label,v]) => `<div>${label}<b>${v == null ? "—" : count(v)}</b></div>`).join("")}</div>`;
  const questions = ["What might explain the spike?", "How convincing is the evidence?"];
  if (previous) questions.push("How does this compare with the other peak?");
  if (related.length) questions.push("Which related pages also jumped?");
  const controls = `<form id="question">
      <div class="prompts">${questions.map(q=>`<button type="button">${q}</button>`).join("")}</div>
      <label class="ask-input"><input aria-label="Ask about this spike" placeholder="Ask about the traffic or sources…" required maxlength="300">
      <button type="submit" aria-label="Send question">${icon("arrow")}</button></label>
      <small>Sending shares this question, your preceding question here, page statistics and the listed reports with OpenAI. AI answers can be wrong.</small>
    </form><div id="history"></div><div id="reply" aria-live="polite"></div>`;
  const citations = items => items.map(row => `<article id="source-${row.id}" class="source">
    <div class="source-title">[${row.id}] ${dateText(row.date)} · ${sourceType(row)}</div>
    <p>${escape(row.text)}</p><div class="citations">${sourceLinks(row)}</div></article>`).join("");
  modal(ask ? "Ask about this spike" : "Spike evidence", `
    <div class="case-heading"><p class="lead">${escape(f.article)} · ${dateText(f.date)}</p>
      <button id="case-notes" class="text">${icon("download")}Case notes</button></div>${facts}
    ${ask ? "" : trafficContext(f)}
    ${previous ? `<p class="muted">Largest other peak <button id="other-peak" class="text">${count(previous.views)} views on ${dateText(previous.date)}${icon("right")}</button></p>` : ""}
    ${ask ? controls : sources.length ? `<button class="primary" id="open-ask">${icon("stars")}Ask about this spike${icon("arrow")}</button>` : ""}
    ${sources.length ? `<h3>Current Events evidence</h3><p class="muted">These reports appeared within two days of the peak. Timing alone cannot establish a cause.</p>${citations(sources)}` : '<p>No related reports found in the five-day window.</p>'}
    ${otherSources.length ? `<h3>Reports near the ${dateText(previous.date)} peak</h3>${citations(otherSources)}` : ""}
    ${ask ? trafficContext(f) : ""}
    ${related.length ? `<h3>Related pages on the same day</h3><p class="muted">Pages in these reports with at least twice their median traffic for that weekday over the preceding eight weeks.</p>
    ${related.map((r,i) => `<button class="related" data-other="${i}">${escape(r.article)}<b>${lift(r.fold)}</b>${icon("right")}</button>`).join("")}` : ""}
    <h3>Detector</h3><p class="muted">Article set · ${setName(state.data.split)}</p><p>${names[state.data.method]} · Score ${currentPeak().score} · Cutoff ${escape(state.data.threshold_label)}</p>
    <p class="muted">${escape(state.data.note || state.data.baseline_kind)} The model score describes the traffic pattern. It cannot establish a news connection.</p>
    <div id="agreement"><button class="text" id="check-models">${icon("bars")}Compare detectors on this date</button></div>`);
  el("case-notes").onclick = saveNotes;
  el("check-models").onclick = compareDetectors;
  if (previous) el("other-peak").onclick = () => selectPeak(state.data.spikes.findIndex(s => s.peak_date === previous.date));
  if (el("open-ask")) el("open-ask").onclick = () => insightDialog(true);
  dialog.querySelectorAll("[data-other]").forEach(button => button.onclick = () => {
    const date = offset(f.date);
    openArticle(related[button.dataset.other].article, {start:date-45, days:90, peak:f.date, nearby:true});
  });
  if (!ask) return;
  let lastQuestion = "";
  const history = el("history");
  const form = el("question"), input = form.querySelector("input"), reply = el("reply");
  form.querySelectorAll(".prompts button").forEach(b => b.onclick = () => { input.value = b.textContent; form.requestSubmit(); });
  form.onsubmit = async event => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || input.disabled) return;
    const controls = form.querySelectorAll("input,button");
    controls.forEach(b => b.disabled = true);
    if (lastQuestion) {
      const previous = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = lastQuestion;
      previous.append(summary, ...reply.childNodes);
      history.append(previous);
    }
    const previous_question = lastQuestion;
    lastQuestion = question;
    input.value = "";
    input.placeholder = "Ask a follow-up about this spike…";
    reply.innerHTML = '<p>Checking the evidence…</p>';
    try {
      const result = await api("insight", {}, {
        method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify({...requestParams(), question, previous_question}),
      });
      const status = {
        offline: "AI is optional. Set OPENAI_API_KEY in the server environment or local .env file to enable it. The traffic and reports work offline.",
        unavailable: "The AI service is unavailable. You can still inspect the original reports below.",
        busy: "The assistant is busy. Try again in a moment.",
        insufficient: "There isn’t enough verified evidence to answer that question. Try asking about the timing or the change in views.",
        no_evidence: "There are no matching reports to support an answer.",
      };
      if (result.status !== "ok") {
        const first = sources[0], days = Math.abs(first.offset);
        const timing = days ? days + (days === 1 ? " day " : " days ") + (first.offset < 0 ? "before" : "after") + " the peak" : "on the peak day";
        const sentences = [
          "The peak reached " + count(f.views) + " views on " + dateText(f.date) + ". The top report appeared " + timing + ". " + (f.day_after != null && f.views > 0 ?
            "Traffic " + (f.day_after < f.views ? "fell" : "changed") + " by " + Math.abs(100 * (f.day_after / f.views - 1)).toFixed(1) +
            "% the next day. " : "") + "Timing alone cannot establish a cause.",
          sourceType(first) + " · " + sources.length + (sources.length === 1 ? " report" : " reports") + " shown. The top result appeared " + timing + ". " +
            (first.kind === "direct" ? "It links directly to this article." : "The relationship is indirect.") + " Timing alone cannot establish a cause.",
        ];
        if (previous) sentences.push("This peak had " + count(f.views) + " views, " + count(Math.abs(f.views-previous.views)) +
          (f.views >= previous.views ? " more" : " fewer") + " than the peak on " + dateText(previous.date) + ".");
        if (related.length) sentences.push("Compared with their typical weekday, these pages also jumped on " +
          dateText(f.date) + " — " + related.map(r => r.article + " (" + lift(r.fold) + ")").join(", ") + ".");
        const summary = sentences[questions.indexOf(question)] || sentences[0];
        reply.innerHTML = `<b>Archive summary</b><p>${escape(summary)}</p><p class="muted">${escape(status[result.status] || status.unavailable)}</p>`;
      } else displayAnswer(reply, result, reports);
    } catch (err) { reply.textContent = err.message; }
    finally {
      const heading = document.createElement("strong");
      heading.className = "question-heading";
      heading.textContent = question;
      reply.prepend(heading);
      controls.forEach(b => b.disabled = false);
      if (reply.isConnected && dialog.open) reply.scrollIntoView({block:"nearest"});
    }
  };
}

async function compareDetectors() {
  const article = state.data.article, date = currentPeak().peak_date;
  const selected = state.data.method, box = el("agreement");
  const methods = [selected, ...state.overview.available.filter(m => m !== selected)];
  box.innerHTML = `<h3>Detector agreement</h3><p class="muted">Each row shows the nearest detected peak within two days of ${dateText(date)}. Select a match to open its chart.</p>` +
    methods.map(key => `<div class="agreement-row" data-method="${key}"><span>${names[key]}</span><span>Checking…</span></div>`).join("");
  // Avoid launching all the compute-heavy alternatives at once.
  const queue = [...box.querySelectorAll(".agreement-row")];
  async function worker() {
    while (dialog.open && box.isConnected && queue.length) {
      const row = queue.shift();
      const method = row.dataset.method;
      const result = row.lastElementChild;
      try {
        const data = method === selected ? state.data : await api("detect", {article,method});
        const distance = peak => Math.abs(offset(peak.peak_date) - offset(date));
        const closest = data.spikes.filter(s => distance(s) <= 2).sort((a,b) => distance(a) - distance(b))[0];
        if (!closest) { result.textContent = "No nearby peak"; continue; }
        const label = closest.peak_date === date ? "Same day" : dateText(closest.peak_date);
        if (method === selected) result.textContent = "Selected";
        else {
          result.innerHTML = `<button class="text">${label}${icon("right")}</button>`;
          result.firstElementChild.onclick = () => openArticle(article, {method,peak:closest.peak_date,compare:chart.peer?.article,days:chart.length,log:chart.scale?"1":"0"});
        }
      } catch { result.textContent = "Unavailable"; }
    }
  }
  box.querySelector("h3").scrollIntoView({block:"start"});
  await Promise.all([worker(),worker()]);
}

function examples() {
  const rows = state.overview.featured.filter(r => r.article !== state.data.article).slice(0,4);
  el("examples").innerHTML = rows.map((r,i) => `
    <button class="card example" data-example="${i}">
      <div class="example-head">${escape(compactTopic(r.category))}${icon("out")}</div>
      <h3>${escape(r.article)}</h3>
      <div class="example-data"><div><b>${compact(r.views)} <span>views</span></b><small>${dateText(r.date)}</small></div>
        ${sparkline(r.trend)}</div>
    </button>`).join("");
  el("examples").querySelectorAll("button").forEach(b => b.onclick = () => {
    const row = rows[b.dataset.example];
    openArticle(row.article, {peak:row.date});
  });
}

function listRows(rows, saved = false) {
  return `<div class="card listing">${rows.map((r,i) => `<div class="list-row">
    <button class="list-item" data-row="${i}">
      <div class="list-title"><b>${escape(r.article)}</b><span>${escape(saved ? names[r.method] + (r.profile ? " · " + r.profile : "") : compactTopic(r.category))}</span></div>
      <div class="list-date">${dateText(r.date)}</div>
      <div class="list-graph">${sparkline(r.trend)}</div>
      <div class="list-views"><b>${count(r.views)}</b><span>views</span></div>
      <div class="list-fold"><b>${lift(r.fold)}</b><span>baseline</span></div>
      ${saved ? "" : `<div class="match ${r.matched ? "yes" : ""}">${r.matched ? "Portal match" : "Unmatched"}</div>`}
      ${icon("right")}
    </button>
    ${saved ? `<button class="square" data-remove="${i}" title="Remove bookmark" aria-label="Remove ${escape(r.article)} from saved">${icon("close")}</button>` : ""}
    </div>`).join("")}</div>`;
}
function bindRows(section, rows) {
  section.querySelectorAll("[data-row]").forEach(b => b.onclick = () => {
    const row = rows[b.dataset.row];
    openArticle(row.article, {peak:row.date, method:row.method,profile:row.profile,compare:row.compare});
  });
}
const filterKeys = ["q","category","year","match","sort","split","role"];
function filters() {
  return Object.fromEntries([...filterKeys.map(k => [k,el("filter-"+k).value]), ["page",state.page],["mode",state.mode]]);
}
function setFilters(params = {}) {
  state.mode = params.mode === "articles" ? "articles" : "spikes";
  for (const k of filterKeys) {
    const input = el("filter-"+k);
    input.value = params[k] || "";
    if (input.selectedIndex === -1) input.selectedIndex = 0;
  }
}
function articlePage() {
  const {q,category,split,role} = filters(), needle = normalize(q);
  const rows = state.articles.filter(a => (!needle || a.key.includes(needle)) && (!category || a.category === category)
    && (!split || a.split === split) && (!role || a.role === role));
  const start = (state.page-1)*12;
  return {total:rows.length,items: rows.slice(start,start+12),page_size:12};
}
function articleRows(rows) {
  return `<div class="card listing">${rows.map((r,i) => `<button class="catalog-item" data-row="${i}" ${r.available ? "" : "disabled"}>
    <div class="list-title"><b>${escape(r.article)}</b><span>${escape(compactTopic(r.category))}</span></div>
    <span>${r.available ? setName(r.split) : "No observations"}</span><span>${escape(r.role)}</span>${icon("right")}</button>`).join("")}</div>`;
}
async function discovery() {
  const id = ++searchId, articles = state.mode === "articles";
  for (const key of ["match","year","sort"]) el("filter-"+key).hidden = articles;
  el("filter-role").hidden = !articles;
  document.querySelectorAll("[data-mode]").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === state.mode));
  el("matches").textContent = "Finding spikes…";
  el("pages").innerHTML = el("catalog").innerHTML = "";
  try {
    const result = articles ? articlePage() : await api("discover", filters());
    if (id !== searchId || state.view !== "discover") return;
    const rows = result.items, last = Math.ceil(result.total/result.page_size);
    el("matches").textContent = articles ? count(result.total) + " articles · Pages without observations are unavailable." : count(result.total) + (result.total === 1 ? " spike" : " spikes") + " · Portal matches are article labels within two days of a peak.";
    el("catalog").innerHTML = rows.length ? (articles ? articleRows(rows) : listRows(rows)) : '<div class="card empty">No results in this selection. Try another topic or reset the filters.</div>';
    bindRows(el("catalog"), rows);
    if (last > 1) {
      el("pages").innerHTML = `<button class="square" aria-label="Previous page" ${state.page === 1 ? "disabled" : ""}>${icon("left")}</button>
        Page ${count(state.page)} of ${count(last)}
        <button class="square" aria-label="Next page" ${state.page >= last ? "disabled" : ""}>${icon("right")}</button>`;
      el("pages").querySelectorAll("button").forEach((b,i) => b.onclick = () => {
        state.page += i ? 1 : -1; record(false); discovery(); window.scrollTo(0,0);
      });
    }
  } catch (err) { if (id === searchId) el("matches").textContent = err.message; }
}

const storageKey = "wikipulse.saved.v1";
let bookmarks = [];
try {
  const items = JSON.parse(localStorage.getItem(storageKey) || "[]");
  if (Array.isArray(items)) bookmarks = items.filter(r => r && typeof r.article === "string" && names[r.method] && Number.isFinite(offset(r.date)));
} catch { /* A private browser can still use in-memory bookmarks. */ }
function savedIndex() {
  return bookmarks.findIndex(r => r.article === state.data?.article && r.date === currentPeak()?.peak_date && r.method === state.data?.method && (r.profile || "balanced") === state.data.profile);
}
function updateSaved() {
  const saved = savedIndex() >= 0;
  el("saved-count").hidden = !bookmarks.length;
  el("saved-count").textContent = bookmarks.length;
  el("save").setAttribute("aria-pressed", saved);
  el("save").title = saved ? "Remove bookmark" : "Save spike";
  el("save").setAttribute("aria-label",el("save").title);
}
function persist() {
  updateSaved();
  try { localStorage.setItem(storageKey,JSON.stringify(bookmarks)); }
  catch { toast("Bookmarks will last until you close this page."); }
}
function savedView() {
  el("bookmarks").innerHTML = bookmarks.length ? listRows(bookmarks,true) :
    `<div class="card empty">${icon("bookmark")}<h2>Save a spike to revisit it</h2><p>Use the bookmark above an article’s chart.</p>
      <button class="text" data-view="discover">Discover spikes${icon("arrow")}</button></div>`;
  bindRows(el("bookmarks"), bookmarks);
  el("bookmarks").querySelectorAll("[data-remove]").forEach(b => b.onclick = () => {
    bookmarks.splice(+b.dataset.remove,1); persist(); savedView();
  });
}

function models() {
  const {methods, peak_report:report, context_report:context, audit} = state.overview.metrics;
  const sorted = Object.entries(methods).sort((a,b)=>b[1].overall.f1-a[1].overall.f1);
  const primary = context?.profiles ? "context_boost" : "peak_boost";
  const best = methods[primary]?.overall, results = primary === "context_boost" ? context : report;
  const pct = x => (x * 100).toFixed(2) + "%";
  el("models").innerHTML = `
    <div class="page-intro"><h1>Model results</h1>
      <p>How often do detected spikes line up with Wikipedia Current Events?</p></div>
    ${best && report?.splits ? `<div class="card benchmark"><div>
      <h2>${names[primary]}</h2><p>Trained on ${count(report.splits.train.articles)} articles. The score threshold of ${context?.profiles?.balanced ?? report.rules.peak_boost.threshold} was chosen for balanced F1 on ${count(report.splits.validation.articles)} separate articles.</p>
      <p>On ${count(report.splits.test.articles)} test articles it matched ${count(best.true_positive_spikes)} of ${count(best.spikes)} alerts and covered ${count(best.covered_events)} of ${count(best.labeled_events)} event dates.</p></div>
      <div class="model-stats"><div>Precision<b>${pct(best.precision)}</b></div><div>Recall<b>${pct(best.recall)}</b></div><div>F1<b>${best.f1.toFixed(4)}</b></div></div>
      </div>` : ""}
    ${context?.profiles ? profileCards(context) : ""}
    <div class="section-head"><h2>Held-out comparison</h2><button class="text" id="metrics-csv">${icon("download")}Export CSV</button></div>
    <div class="card metric-table"><table><thead><tr><th>Detector</th><th>Spikes</th><th>Precision</th><th>Recall</th><th>F1</th><th>Explore</th></tr></thead>
      <tbody>${sorted.map(([key,{overall:m}])=>`<tr class="${key === primary ? "best" : ""}"><th>${escape(names[key] || key)}</th>
        <td>${count(m.spikes)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td>
        <td><div class="bar-cell"><span style="--size:${100*m.f1/sorted[0][1].overall.f1}%"></span>${m.f1.toFixed(4)}</div></td>
        <td>${state.overview.available.includes(key) ? `<button class="text" data-try="${key}" aria-label="Explore with ${names[key]}">Try${icon("arrow")}</button>` : "—"}</td></tr>`).join("")}</tbody>
    </table></div>
    ${context?.profiles ? `<div class="review-errors">
      <button class="text" id="inspect-missed">${icon("search")}Inspect ${count(best.missed_events)} missed dates${icon("right")}</button>
      <button class="text" id="inspect-unmatched">Review ${count(best.false_positive_spikes)} unmatched alerts${icon("right")}</button>
    </div>` : ""}
    <div class="model-notes">
      <section><h3>What counts as a match?</h3><p>Precision measures the share of alerts near an event. Recall counts distinct event dates covered. Both use a two-day margin around each alert. F1 is their harmonic mean. Missing pages still count toward recall.</p></section>
      <section><h3>What does the score tell us?</h3><p>Portal links are incomplete. They can miss genuine interest and include incidental mentions. The test covers pages selected from Current Events. Scores measure agreement with these labels, never proof of cause.</p></section>
      <section><h3>How are the models different?</h3><p>Context Boost adds title features and traffic from training pages with similar names. Peak Boost uses traffic alone. Local Boost omits long-range features. They all use later observations. The CNN and classifier also use co-mentions. The interactive Isolation Forest fits one article, while its benchmark fits the corpus.</p></section>
    </div>
    ${results?.test_article_bootstrap_95 ? `<p class="muted">${names[primary]} F1 · 95% article bootstrap interval ${results.test_article_bootstrap_95.f1.join("–")} from 1,000 resamples. The site can explore training and validation pages too.</p>` : ""}`;
  el("models").querySelectorAll("[data-profile]").forEach(b => b.onclick = () =>
    openArticle(state.data?.article || defaultArticle,{method:"context_boost", profile:b.dataset.profile, peak:currentPeak()?.peak_date}));
  if (el("inspect-missed")) {
    el("inspect-missed").onclick = reviewMisses;
    el("inspect-unmatched").onclick = () => {
      setFilters({split:"test",match:"no"});
      state.page = 1;
      navigate("discover");
    };
  }
  if (audit?.retrieval) {
    const r = audit.retrieval;
    el("models").insertAdjacentHTML("beforeend", `
      <details class="card audit"><summary>How sensitive is the result to timing?</summary>
      <p>Using the same detected peaks, the F1 score changes with the allowed distance between a peak and an event date.</p>
      <div class="day-stats">${Object.entries(audit.by_window_days).map(([days,m]) =>
        `<div>${days === "0" ? "Same day" : "±" + days + (days === "1" ? " day" : " days")}<b>${m.f1.toFixed(4)}</b></div>`).join("")}</div>
      <h3>Evidence retrieval</h3><p>Of ${count(r.matched_alerts)} alerts matched to a portal date, the first result reproduced a reference excerpt for ${count(r.exact_first)}. The portal also supplied the labels. This check measures lookup consistency. It does not grade AI answers.</p></details>`);
  }
  el("models").querySelectorAll("[data-try]").forEach(b => b.onclick = () => openArticle(state.data?.article || defaultArticle, {method:b.dataset.try, peak:currentPeak()?.peak_date}));
  el("metrics-csv").onclick = () => download("model-results.csv", ["method","spikes","precision","recall","f1","covered_events","labeled_events"],
    sorted.map(([key,{overall:m}])=>[key,m.spikes,m.precision,m.recall,m.f1,m.covered_events,m.labeled_events]));
}

function download(name, headers, rows) {
  const csv = [headers,...rows].map(row => row.map(value => {
    let text = String(value ?? "");
    if (typeof value === "string" && /^[=+@\-\t\r]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"','""') + '"';
  }).join(",")).join("\r\n");
  saveFile(name,csv,"text/csv");
}
function saveFile(name,text,type) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], {type:type+";charset=utf-8"}));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),1000);
}

const search = el("search"), options = el("options");
let suggestions = [], highlighted = -1;
const normalize = q => q.toLowerCase().normalize("NFKD").replace(/\p{M}/gu,"").replaceAll("_"," ").trim();
function closeSearch() {
  options.hidden = true;
  search.setAttribute("aria-expanded","false");
  search.removeAttribute("aria-activedescendant");
  highlighted = -1;
}
function suggest() {
  const q = normalize(search.value);
  if (!state.overview?.featured) return;
  const ranked = [];
  if (q) {
    for (const a of state.articles) {
      const pos = a.key.indexOf(q);
      if (pos >= 0 && a.available) ranked.push([a.key === q ? -1 : pos,a.article.length,a]);
    }
    ranked.sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
  }
  suggestions = q ? ranked.slice(0,7).map(r=>r[2]) : state.overview.featured;
  if (q && normalize(suggestions[0]?.article || "") !== q) {
    suggestions.push({article:search.value.trim(),category:"Look up via Wikimedia ↗", remote:true});
  }
  highlighted = suggestions.length ? 0 : -1;
  options.innerHTML = suggestions.map((a,i) => `<div role="option" id="option-${i}" data-option="${i}" aria-selected="${i === 0}">
    ${icon(a.remote?"search":"wave")}<div><b>${escape(a.article)}</b><small>${escape(compactTopic(a.category))}</small></div></div>`).join("");
  options.hidden = !suggestions.length;
  search.setAttribute("aria-expanded",String(!options.hidden));
  if (!options.hidden) search.setAttribute("aria-activedescendant","option-0");
}
function pickSuggestion(i) {
  const item = suggestions[i];
  if (!item) return;
  search.value = "";
  search.blur();
  openArticle(item.article,{peak:item.date});
}
search.oninput = search.onfocus = suggest;
search.onkeydown = e => {
  if (e.key === "Escape") { e.preventDefault(); closeSearch(); search.blur(); }
  if (e.key === "Enter" && !options.hidden) { e.preventDefault(); pickSuggestion(highlighted); }
  if (["ArrowUp","ArrowDown"].includes(e.key) && suggestions.length) {
    e.preventDefault();
    if (options.hidden) suggest();
    highlighted = (highlighted + (e.key === "ArrowUp" ? -1 : 1) + suggestions.length) % suggestions.length;
    [...options.children].forEach((b,i)=>b.setAttribute("aria-selected",i===highlighted));
    search.setAttribute("aria-activedescendant","option-"+highlighted);
    el("option-"+highlighted).scrollIntoView({block:"nearest"});
  }
};
options.onmousedown = e => e.preventDefault();
options.onclick = e => { const row = e.target.closest("[data-option]"); if (row) pickSuggestion(+row.dataset.option); };
document.addEventListener("focusin",e=>{ if (!e.target.closest(".search-wrap")) closeSearch(); });
document.addEventListener("click",e=>{
  if (!e.target.closest(".search-wrap")) closeSearch();
  const button = e.target.closest("[data-view]");
  if (button) navigate(button.dataset.view);
});
document.addEventListener("keydown",e=>{
  if (e.key === "/" && !dialog.open && !e.metaKey && !e.ctrlKey && !e.target.matches("input,select,textarea")) {
    e.preventDefault(); search.focus();
  }
});
el("save").onclick = () => {
  const peak = currentPeak(), index = savedIndex();
  if (index >= 0) bookmarks.splice(index,1);
  else bookmarks.unshift({article:state.data.article,method:state.data.method,profile:state.data.method==="context_boost"?state.data.profile:null,compare:chart.peer?.article,date:peak.peak_date,views:peak.peak_views,fold:peak.peak_fold});
  toast(index >= 0 ? "Bookmark removed" : "Spike saved in this browser");
  persist();
};
el("copy").onclick = async () => {
  record(false);
  try { await navigator.clipboard.writeText(location.href); toast("Link copied"); }
  catch { modal("Link to this view",`<input class="url" readonly value="${escape(location.href)}">`); dialog.querySelector("input").select(); }
};
el("export").onclick = () => {
  const d = state.data, dates = new Set(d.spikes.map(s=>s.peak_date));
  download(d.article.replace(/[^\p{L}\p{N}-]+/gu,"-") + "-" + d.method + ".csv",
    ["article","method","date","views","baseline","fold","score","flagged","is_peak","profile","other_article","other_views"],
    d.points.map(p=>[d.article,d.method,p.date,p.views,p.seasonal_median,p.fold,p.score,p.flagged,dates.has(p.date),d.method==="context_boost"?d.profile:"",chart.peer?.article,chart.peer?.values[offset(p.date)]]));
};
el("previous").onclick = () => selectPeak(chart.selected-1);
el("next").onclick = () => selectPeak(chart.selected+1);
el("position").onclick = el("all-peaks").onclick = () => {
  modal("Detected spikes",`<p class="muted">All years · ${escape(state.data.article)} · ${names[state.data.method]}</p>`+
    state.data.spikes.map((s,i)=>`<button class="peak-row ${i === chart.selected ? "active" : ""}" data-index="${i}">${dateText(s.peak_date)} <b>${count(s.peak_views)} views</b><span>${lift(s.peak_fold)}</span>${icon("right")}</button>`).join(""));
  dialog.querySelectorAll("[data-index]").forEach(b => b.onclick = () => selectPeak(+b.dataset.index));
};
el("window").onclick = () => {
  modal("Jump to a year",[2023,2024,2025].map(y=>`<button class="related" data-year="${y}">${y}${icon("right")}</button>`).join(""));
  dialog.querySelectorAll("[data-year]").forEach(b => b.onclick = () => {
    chart.length = b.dataset.year === "2024" ? 366 : 365;
    chart.move(offset(b.dataset.year + "-01-01")); dialog.close();
  });
};
el("compare-pages").onclick = compareDialog;
el("remove-peer").onclick = () => { setPeer(null); chart.draw(); record(true); };
el("method").onchange = el("profile").onchange = () => openArticle(state.data.article, {
  method:el("method").value, profile:el("profile").value, peak:currentPeak()?.peak_date,
  days:chart.length, log:chart.scale?"1":"0", compare:chart.peer?.article,
});
el("about").onclick = el("guide").onclick = () => {
  const o=state.overview, d=state.data;
  modal("Data & methods",`
    <p>WikiPulse explores daily user pageviews on English Wikipedia from January 2023 through December 2025. The study catalog contains ${count(o.study_articles)} pages. ${count(o.pages_with_views)} have traffic data.</p>
    <h3>Reading the chart</h3><p>The solid line shows views. The dashed line shows the model’s baseline. Gaps mean no observation. Select an orange peak for details. Use the strip below the chart to move through time, or choose a year from the date label.</p>
    ${d ? `<h3>${names[d.method]}</h3><p>${escape(d.note || "The detector compares daily log views with the median of recent matching weekdays.")} The cutoff is ${escape(d.threshold_label)}.</p>` : ""}
    <h3>Sensitivity</h3><p>Balanced gives equal weight to precision and recall. Focused flags fewer, stronger candidates. Broad catches more events with more unmatched alerts. The Models tab compares all three.</p>
    <h3>Reading the sources</h3><p>After detection, we look for direct links, topic links and title mentions in Current Events within two days. Headlines and pageviews can coincide for unrelated reasons. Missing reports leave some spikes unexplained.</p>
    <p>Views come from Wikimedia. Event excerpts are attributed to Wikipedia contributors through the linked Current Events pages and are available under <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank" rel="noreferrer">CC BY-SA 4.0</a>. Outside the study, exact titles use the Wikimedia API.</p>
    <button class="text" data-view="models">Compare model results${icon("arrow")}</button>`);
};
el("close").onclick = () => dialog.close();
dialog.onclick = e => { if(e.target === dialog) {
  const b = dialog.getBoundingClientRect();
  if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) dialog.close();
}};
let filterTimer;
function refilter() { state.page=1; record(false); discovery(); }
for (const key of filterKeys) {
  const control = el("filter-"+key);
  if (key === "q") control.oninput = () => { clearTimeout(filterTimer); filterTimer=setTimeout(()=>{ if (state.view === "discover") refilter(); },150); };
  else control.onchange = refilter;
}
el("reset").onclick = () => { setFilters({mode:state.mode}); refilter(); };
document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
  state.mode = b.dataset.mode;
  refilter();
});

async function boot() {
  try {
    state.overview = await api("overview");
    const o = state.overview;
    if (!o.available) {
      el("notice").textContent = "This server is running an older version. Restart src/prototype.py to load WikiPulse.";
      return;
    }
    el("method").innerHTML = o.available.map(id=>`<option value="${id}">${names[id]}</option>`).join("");
    el("index-size").textContent = count(o.peaks) + " detected peaks across " + count(o.pages_with_peaks) + " articles · " + names[o.index_method] + " · 2023–2025";
    el("filter-category").innerHTML = '<option value="">All topics</option>' + Object.keys(o.category_sizes).sort().map(c=>`<option value="${escape(c)}">${escape(compactTopic(c))}</option>`).join("");
    updateSaved();
    route();
    window.onpopstate = route;
    const catalog = await api("articles");
    state.articles = catalog.articles.map(r=>({...r,key:normalize(r.article)}));
    if (document.activeElement === search) suggest();
    if (state.view === "discover" && state.mode === "articles") discovery();
  } catch { showNotice("The local archive could not be loaded. Check the server and reload."); }
}
boot();
