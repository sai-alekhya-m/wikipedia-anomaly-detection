"use strict";

// Comparison is only a visual layer. The selected detector always scores the primary series.
function compareDialog() {
  modal("Compare articles", `<p class="lead">${escape(state.data.article)}</p>
    <p class="muted">Add a second line using the same dates and view counts. Log scale helps when the pages have very different traffic.</p>
    <input id="peer-search" class="url" type="search" placeholder="Find a page in the archive" aria-label="Comparison article" maxlength="255">
    <div id="peer-options"></div>`);
  const input = el("peer-search"), options = el("peer-options");
  function refresh() {
    const q = normalize(input.value);
    const choices = q ? state.articles.filter(a => a.available && a.key.includes(q))
      .sort((a,b) => a.key.indexOf(q)-b.key.indexOf(q) || a.key.length-b.key.length) :
      [...(state.evidence?.related || []), ...bookmarks, ...state.overview.featured];
    const unique = new Set([state.data.article]);
    const list = choices.filter(a => !unique.has(a.article) && unique.add(a.article)).slice(0,8);
    options.innerHTML = (q ? "" : '<h3>Suggested pages</h3>') + (list.length ? list.map((a,i) =>
      `<button class="related" data-peer="${i}">${escape(a.article)}${icon("plus")}</button>`).join("") :
      '<p class="muted">No other pages found. Try a shorter title.</p>');
    options.querySelectorAll("[data-peer]").forEach(b => b.onclick = () => {
      dialog.close();
      loadPeer(list[b.dataset.peer].article, true);
    });
  }
  input.oninput = refresh;
  input.onkeydown = e => { if (e.key === "Enter") options.querySelector("button")?.click(); };
  refresh();
  input.focus();
}

let peerRequest = 0;
function setPeer(peer) {
  ++peerRequest;
  chart.peer = peer;
  el("compare-row").hidden = !peer;
  el("compared-title").textContent = peer?.article || "";
  el("compare-pages").disabled = false;
}
async function loadPeer(article, push = false) {
  if (!article || article === state.data.article || state.view !== "explore") return;
  const id = ++peerRequest, active = requestId;
  el("compare-pages").disabled = true;
  try {
    const result = await api("detect", {article, method:"seasonal_median"});
    if (id !== peerRequest || active !== requestId || state.data.article === result.article) return;
    const values = Array(DAYS).fill(null);
    for (const point of result.points) values[offset(point.date)] = point.views;
    setPeer({article:result.article, values});
    chart.draw();
    if (push) record(true);
  } catch (err) {
    if (id === peerRequest && active === requestId) toast(err.message);
  } finally {
    if (id === peerRequest) el("compare-pages").disabled = false;
  }
}

function profileCards(report) {
  const descriptions = {focused:"Fewer unmatched alerts", balanced:"Best validation F1", broad:"Find more event dates"};
  const pct = v => (v * 100).toFixed(1) + "%";
  return `<div class="section-head"><h2>Choose a sensitivity</h2></div>
    <p class="muted">Context Boost uses cutoffs chosen on validation articles. These results show the trade-off on the test set.</p>
    <div class="profiles">${Object.entries(report.profiles).map(([key,threshold]) => {
      const m = report.test[key];
      return `<button class="card profile-card" data-profile="${key}">
        <strong>${key} ${icon("arrow")}</strong><span>${descriptions[key]} · Cutoff ${threshold.toFixed(2)}</span>
        <div class="pr-track"><i style="width:${pct(m.precision)}"></i></div>
        <b>${pct(m.precision)} precision</b> · ${count(m.false_positive_spikes)} unmatched
        <div class="pr-track recall"><i style="width:${pct(m.recall)}"></i></div>
        <b>${pct(m.recall)} recall</b> · ${count(m.covered_events)} dates covered
      </button>`;
    }).join("")}</div>`;
}

function trafficContext(f) {
  const days = f.days_to_below_half;
  const annual = f.same_date_other_years.map(v=>v.date.slice(0,4)+" · "+count(v.views)).join("   /   ");
  return `${days ? `<p>Views fell below half the peak after ${days} ${days===1?"day":"days"}.</p>` : ""}
    ${annual ? `<p class="muted">Same date in other years<br>${annual}</p>` : ""}`;
}

function saveNotes() {
  const {facts:f, sources, comparison_sources} = state.evidence;
  const d = state.data;
  const views = n => n == null ? "Unavailable" : count(n);
  const lines = [
    "# " + f.article + " · " + f.date, "", d.wikipedia, "",
    "English Wikipedia daily user pageviews · " + setName(d.split) + " article",
    names[d.method] + (d.method === "context_boost" ? " · " + d.profile : "") + " · " + d.threshold_label,
    "", "| Day | Views |", "|---|---:|", "| Previous | "+views(f.day_before)+" |",
    "| Peak | "+views(f.views)+" |", "| Following | "+views(f.day_after)+" |",
    "", "Baseline ("+f.baseline_kind+") · "+views(f.daily_baseline)+" views",
    ...f.same_date_other_years.map(item=>"- "+item.date+" · "+views(item.views)+" views"),
  ];
  if (chart.peer) lines.push("", chart.peer.article+" on "+f.date+" · "+views(chart.peer.values[offset(f.date)])+" views");
  const other = f.largest_other_detected_peak;
  if (other) lines.push("", "Largest other detected peak · "+other.date+" · "+count(other.views)+" views");
  lines.push("", "## Current Events references", "", "Reports within two days are leads. Timing alone cannot establish why readers visited.", "");
  if (!sources.length) lines.push("No matching report found.");
  for (const row of [...sources, ...comparison_sources]) {
    lines.push("- Report dated "+row.date+" for peak on "+row.peak_date+" · "+sourceType(row),
      "  "+row.portal, ...row.urls.map(link=>"  "+link.url));
  }
  lines.push("", "Pageviews from Wikimedia. Reports by Wikipedia contributors (CC BY-SA 4.0).", "");
  saveFile("WikiPulse-"+f.date+".md",lines.join("\n"),"text/markdown");
}

function displayAnswer(reply, result, rows) {
  reply.innerHTML = `<b>${icon("stars")}AI analysis</b><p>${escape(result.answer)}</p>
    ${result.citations.map((id,i) => `<button class="quote" data-ref="${id}"><b>Source [${id}] · ${dateText(rows[id-1].date)}</b>
    <span>“${escape(result.quotes[i])}” ${icon("right")}</span></button>`).join("")}
    <small>Check the passages below. A matching quote does not establish the explanation.</small>`;
  reply.querySelectorAll("[data-ref]").forEach((b,i) => b.onclick = () => {
    const quote = result.quotes[i], article = el("source-"+b.dataset.ref);
    const p = article.querySelector("p"), text = p.textContent, index = text.indexOf(quote);
    if (index >= 0) {
      const mark = document.createElement("mark");
      mark.textContent = quote;
      p.replaceChildren(text.slice(0,index), mark, text.slice(index+quote.length));
    }
    article.scrollIntoView({block:"center"});
  });
}

async function reviewMisses() {
  modal("Missed test dates", '<p id="loading-misses">Loading labeled dates…</p>');
  const pending = el("loading-misses");
  let cases;
  try {
    cases = await api("misses");
    if (!dialog.open || !pending.isConnected) return;
    if (!cases.length) throw Error("Run the missed-date audit to inspect these cases.");
  } catch (err) { pending.textContent = err.message; return; }
  const reasons = {
    missing:"No observations in the window",
    candidate:"No candidate peak in the window",
    threshold:"Below even the Broad cutoff",
    broad:"Recovered with Broad",
  };
  const counts = Object.keys(reasons).map(k => [k,cases.filter(r=>r.reason===k).length]);
  modal("Missed test dates", `<p>Balanced missed these Current Events dates. Open a row to check the report and daily views within two days of the label.</p>
    <input class="url" type="search" id="miss-title" placeholder="Filter articles" aria-label="Filter missed dates by article">
    <select class="url" id="reason" aria-label="Reason for a missed date">
      <option value="">All reasons · ${count(cases.length)}</option>
      ${counts.map(([k,n])=>`<option value="${k}">${reasons[k]} · ${count(n)}</option>`).join("")}
    </select>
    <div class="case-heading"><p class="muted" id="miss-count"></p>
    <button class="text" id="miss-export">${icon("download")}CSV</button></div>
    <div id="missed"></div><div id="miss-nav" class="pager"></div>`);
  const query = el("miss-title"), reason = el("reason"), box = el("missed");
  function render(page=0) {
    const q = normalize(query.value);
    const rows = cases.filter(r=>(!reason.value || r.reason===reason.value) && normalize(r.article).includes(q));
    el("miss-count").textContent = count(rows.length)+" labeled dates";
    el("miss-export").disabled = !rows.length;
    el("miss-export").onclick = () => download("missed-dates.csv",
      ["article","label_date","reason","best_candidate","score","day_minus_2","day_minus_1","label_day","day_plus_1","day_plus_2"],
      rows.map(r=>[r.article,r.date,reasons[r.reason],r.candidate_date,r.score,...r.traffic]));
    const items = rows.slice(page*6,page*6+6);
    box.innerHTML = items.map((r,i) => {
      const date = new Date(r.date);
      const stamp = date.getUTCFullYear()+"_"+date.toLocaleString("en-US",{timeZone:"UTC",month:"long"})+"_"+date.getUTCDate();
      return `<details class="miss-item"><summary>${escape(r.article)} · ${dateText(r.date)}
        <small>${reasons[r.reason]}</small></summary>
        <div class="miss-traffic">${r.traffic.map((v,d)=>`<div>${dateText(isoDay(offset(r.date)+d-2),"tick")}<b>${v==null?"—":count(v)}</b></div>`).join("")}</div>
        ${r.score ? `<p class="muted">Best candidate on ${dateText(r.candidate_date)} · Score ${Number(r.score).toFixed(4)}</p>` : ""}
        <p>${escape(r.report)}</p><div class="citations">
        <a href="https://en.wikipedia.org/wiki/Portal:Current_events/${stamp}" target="_blank" rel="noreferrer">Current Events ${icon("out")}</a>
        ${r.reason==="broad"?`<button class="text" data-recovery="${i}">See peak in Broad ${icon("right")}</button>`:""}</div></details>`;
    }).join("");
    box.querySelectorAll("[data-recovery]").forEach(b=>b.onclick=()=>{
      const item = items[b.dataset.recovery];
      openArticle(item.article,{profile:"broad",peak:item.candidate_date,days:30});
    });
    const last = Math.ceil(rows.length/6);
    el("miss-nav").innerHTML = last<=1 ? "" : `<button class="square" aria-label="Previous cases" ${page?"":"disabled"}>${icon("left")}</button>
      ${page+1} of ${last}<button class="square" aria-label="Next cases" ${page+1===last?"disabled":""}>${icon("right")}</button>`;
    el("miss-nav").querySelectorAll("button").forEach((b,i)=>b.onclick=()=>{render(page+(i?1:-1));dialog.scrollTop=0;});
  }
  query.oninput = reason.onchange = () => render();
  render();
}
