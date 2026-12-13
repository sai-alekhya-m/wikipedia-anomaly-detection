/* All offsets are UTC calendar days. Break paths across missing observations. */
const DAY = 86400000;
const START = Date.UTC(2023, 0, 1);
const DAYS = (Date.UTC(2026, 0, 1) - START) / DAY;
const offset = iso => (Date.parse(iso) - START) / DAY;
const isoDay = i => new Date(START + i * DAY).toISOString().slice(0, 10);
const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
const dateText = (iso, mode = "short") => new Date(iso).toLocaleDateString("en-US", {
  timeZone: "UTC", month: mode === "long" ? "long" : "short",
  day: mode === "month" ? undefined : "numeric", year: mode === "tick" ? undefined : "numeric",
});
const count = x => Math.round(x).toLocaleString("en-US");
const lift = x => x == null ? "—" : (x < 0.1 ? "<0.1" : x.toLocaleString("en-US", { maximumFractionDigits: 1 })) + "×";
const compact = x => x.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 });
const el = id => document.getElementById(id);

function paths(values, x, y, floor, stroke, shade = "") {
  let result = "", line = "", firstX, lastX;
  function flush() {
    if (!line) return;
    if (shade) result += `<path fill="${shade}" d="${line}L${lastX} ${floor}H${firstX}Z"/>`;
    result += `<path class="${stroke}" fill="none" d="${line}"/>`;
    line = "";
  }
  values.forEach((v, i) => {
    if (v == null) { flush(); return; }
    lastX = x(i).toFixed(2);
    if (!line) firstX = lastX;
    line += (line ? "L" : "M") + lastX + " " + y(v).toFixed(2);
  });
  flush();
  return result;
}

function sparkline(values) {
  if (!values?.length) return "";
  const high = Math.max(1, ...values);
  const x = i => i * 116 / (values.length - 1) + 3;
  const y = v => 36 - Math.sqrt(v / high) * 31;
  const c = Math.floor(values.length / 2);
  return `<svg class="spark" viewBox="0 0 122 40" preserveAspectRatio="none" aria-hidden="true">
    ${paths(values, x, y, 38, "spark-line", "var(--mint)")}
    <circle cx="${x(c)}" cy="${y(values[c])}" r="3" fill="var(--orange)" stroke="white"/></svg>`;
}

class TrafficChart {
  constructor(onSelect, onChange) {
    this.onSelect = onSelect;
    this.onChange = onChange;
    this.scale = false;
    this.length = 90;
    this.start = 0;
    this.selected = -1;
    this.svg = el("chart");
    el("log").onchange = e => { this.scale = e.target.checked; this.draw(); this.onChange(); };
    el("earlier").onclick = () => this.move(this.start - Math.ceil(this.length / 2));
    el("later").onclick = () => this.move(this.start + Math.ceil(this.length / 2));
    el("ranges").onclick = e => {
      if (!e.target.dataset.days) return;
      const size = e.target.dataset.days;
      this.focus(size === "all" ? DAYS : Number(size));
      this.onChange();
    };
    el("scrollbar").oninput = e => this.move(Number(e.target.value));
    new ResizeObserver(() => this.draw()).observe(el("plot"));
    this.svg.onpointermove = e => this.hover(e);
    this.svg.onpointerleave = () => this.unhover();
    this.svg.onclick = e => {
      const target = e.target.closest("[data-peak]");
      if (target) this.onSelect(Number(target.dataset.peak));
      else this.hover(e);
    };
    this.svg.onkeydown = e => {
      if (["Enter", " "].includes(e.key) && e.target.dataset.peak != null) {
        e.preventDefault();
        this.onSelect(Number(e.target.dataset.peak));
      }
    };
  }

  setData(data, selected, length, start, scale) {
    this.points = Array(DAYS).fill(null);
    for (const p of data.points) this.points[offset(p.date)] = p;
    this.spikes = data.spikes;
    this.selected = selected;
    this.scale = el("log").checked = scale;
    if (start == null) this.focus(length);
    else { this.length = length; this.start = clamp(start, 0, DAYS - length); this.draw(); }
  }

  focus(length = this.length) {
    const peak = this.spikes[this.selected];
    const max = this.points.reduce((best, p) => p && (!best || p.views > best.views) ? p : best, null);
    const day = offset(peak?.peak_date || max?.date || isoDay(0));
    this.length = length;
    this.start = clamp(day - Math.floor(length * 0.60), 0, DAYS - length);
    this.draw();
  }

  move(start) {
    this.start = clamp(start, 0, DAYS - this.length);
    this.draw();
    this.onChange();
  }

  draw() {
    const w = el("plot").clientWidth, h = el("plot").clientHeight;
    if (!this.points || w < 100 || !h) return;
    el("tooltip").hidden = true;
    const end = this.start + this.length - 1;
    const series = this.points.slice(this.start, end + 1);
    const views = series.map(p => p?.views ?? null);
    const normal = series.map(p => p?.seasonal_median ?? null);
    const l = w < 430 ? 39 : 50, r = w - 12, top = 36, bottom = h - 32;
    const other = this.peer?.values.slice(this.start, end+1) || [];
    if (this.peer) {
      const observed = other.filter(v => v != null), max = Math.max(...observed);
      el("compared-range").textContent = observed.length ?
        "High of " + count(max) + " views on " + dateText(isoDay(this.start + other.indexOf(max))) + " in this window" : "No observations in this window";
    }
    const high = Math.max(1, ...views, ...normal, ...other);
    const unit = 10 ** Math.floor(Math.log10(high / 4));
    const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(v => v * unit >= high / 4) * unit;
    const maximum = this.scale ? Math.max(1, Math.ceil(Math.log10(1 + high))) : step * 4;
    const x = j => l + j / (this.length - 1) * (r - l);
    const y = v => bottom - (this.scale ? Math.log10(1 + Math.max(0, v)) : Math.max(0, v)) / maximum * (bottom - top);
    this.axes = { x, y, l, r, top, bottom, series };
    const ticks = this.scale ? Array.from({ length: maximum + 1 }, (_, n) => 10 ** n - 1)
                             : [0, step, 2 * step, 3 * step, 4 * step];
    const labels = ticks.map(t => `<line class="gridline" x1="${l}" x2="${r}" y1="${y(t)}" y2="${y(t)}"/>
      <text x="${l - 11}" y="${y(t) + 4}" text-anchor="end">${compact(t)}</text>`).join("");
    const n = clamp(Math.floor((r - l) / (this.length <= 100 ? 89 : 114)), 2, 7);
    let dates = "";
    for (let k = 0; k <= n; k++) {
      const j = Math.round(k * (this.length - 1) / n);
      dates += `<text x="${x(j)}" y="${h - 7}" text-anchor="${k === 0 ? "start" : k === n ? "end" : "middle"}">${dateText(isoDay(this.start + j), this.length <= 100 ? "tick" : "month")}</text>`;
    }
    let marks = "", chosen = "", visible = 0;
    this.spikes.forEach((s, i) => {
      const j = offset(s.peak_date) - this.start;
      if (j < 0 || j >= this.length) return;
      visible++;
      const px = x(j), py = y(s.peak_views), active = this.selected === i;
      const radius = active ? 6 : this.spikes.length > 20 ? 3.5 : 5;
      const label = dateText(s.peak_date, "tick") + " · " + compact(s.peak_views);
      const left = clamp(px - 60, l - 4, r - 116);
      const marker = `<g data-peak="${i}" role="button" tabindex="0" aria-label="${dateText(s.peak_date)}, ${count(s.peak_views)} pageviews">
        ${active ? `<line x1="${px}" x2="${px}" y1="${py}" y2="${bottom}" class="focus-line"/>
          <rect x="${left}" y="${py - 35}" width="120" height="25" rx="6" fill="#253c40"/>
          <text x="${left + 60}" y="${py - 18}" class="label" text-anchor="middle">${label}</text>` : ""}
        <circle cx="${px}" cy="${py}" r="12" class="hit" fill="var(--orange)" opacity="${active ? 0.20 : 0}"/>
        <circle cx="${px}" cy="${py}" r="${radius}" fill="var(--orange)" stroke="white" stroke-width="2"/></g>`;
      if (active) chosen = marker;
      else marks += marker;
    });
    this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const focusedPeak = this.svg.contains(document.activeElement) ? document.activeElement.dataset.peak : null;
    this.svg.innerHTML = `<defs><linearGradient id="area" x2="0" y2="1">
      <stop offset="0" stop-color="#12ac95" stop-opacity=".28"/><stop offset="1" stop-color="#12ac95" stop-opacity=".025"/>
      </linearGradient></defs>${labels}${dates}
      ${paths(views, x, y, bottom, "series-line", "url(#area)")}
      ${paths(normal, x, y, bottom, "base-line")}
      ${paths(other, x, y, bottom, "peer-line")}
      ${!series.some(Boolean) ? `<text x="${(l+r)/2}" y="${h/2}" text-anchor="middle">No observations in this period</text>` : ""}
      <g id="cursor" pointer-events="none"></g>${marks}${chosen}`;
    if (focusedPeak != null) this.svg.querySelector(`[data-peak="${focusedPeak}"]`)?.focus({preventScroll:true});
    const startISO = isoDay(this.start), endISO = isoDay(end);
    el("window").textContent = dateText(startISO, startISO.slice(0,4) === endISO.slice(0,4) ? "tick" : "short") + " – " + dateText(endISO);
    el("earlier").disabled = this.start === 0;
    el("later").disabled = end === DAYS - 1;
    el("peak-total").textContent = visible + (visible === 1 ? " spike" : " spikes");
    for (const button of el("ranges").children) {
      button.setAttribute("aria-pressed", (Number(button.dataset.days) || DAYS) === (this.length === 366 ? 365 : this.length));
    }
    this.mini(w);
  }

  mini(w) {
    const node = el("mini"), slider = el("scrollbar");
    const values = this.points.map(p => p?.views ?? null);
    const high = Math.max(...values, 1);
    const x = i => 4 + (w - 8) * i / DAYS;
    const y = v => 34 - (v / high) ** 0.45 * 29;
    const width = x(this.length) - 4, left = x(this.start), right = left + width;
    node.setAttribute("viewBox", `0 0 ${w} 38`);
    node.innerHTML = paths(values, x, y, 36, "mini-line", "#d7eae6") +
      `<rect x="${left}" y="1" width="${width}" height="36" rx="4" fill="#008a7610" stroke="#279589"/>
      ${[left, right].map(v => `<rect x="${v-4}" y="7" width="8" height="24" rx="3" fill="var(--teal)"/>
      <line x1="${v}" x2="${v}" y1="15" y2="23" stroke="white"/>`).join("")}`;
    slider.max = DAYS - this.length;
    slider.value = this.start;
    slider.setAttribute("aria-valuetext", el("window").textContent);
    slider.disabled = this.length === DAYS;
    slider.style.setProperty("--thumb", width + "px");
  }

  hover(event) {
    const { x, y, l, r, top, bottom, series } = this.axes;
    const box = this.svg.getBoundingClientRect();
    const j = clamp(Math.round((event.clientX - box.left - l) * (this.length - 1) / (r-l)), 0, this.length - 1);
    const p = series[j], tip = el("tooltip");
    if (!this.peer && event.target.closest("[data-peak]") && event.target.closest("[data-peak]").dataset.peak === String(this.selected)) {
      this.unhover();
      return;
    }
    el("cursor").innerHTML = `<line x1="${x(j)}" x2="${x(j)}" y1="${top}" y2="${bottom}" stroke="#98aaa7" stroke-dasharray="3 3"/>
      ${p ? `<circle cx="${x(j)}" cy="${y(p.views)}" r="4" fill="var(--teal)" stroke="white"/>` : ""}`;
    tip.innerHTML = `<strong>${dateText(isoDay(j+this.start))}</strong>` + (p ?
      `<div>Views <b>${count(p.views)}</b></div><div>Baseline <b>${p.seasonal_median == null ? "—" : count(p.seasonal_median)}</b></div>` : "No observation");
    if (this.peer) {
      const value = this.peer.values[this.start + j];
      tip.insertAdjacentHTML("beforeend", `<div class="peer-label"><span>${escape(this.peer.article)}</span> <b>${value == null ? "—" : count(value)}</b></div>`);
      if (value != null) el("cursor").insertAdjacentHTML("beforeend", `<circle cx="${x(j)}" cy="${y(value)}" r="4" fill="#8054be" stroke="white"/>`);
    }
    tip.hidden = false;
    tip.style.left = clamp(x(j) + (x(j) > box.width / 2 ? -tip.offsetWidth-12 : 12), 0, box.width-tip.offsetWidth) + "px";
    tip.style.top = clamp(event.clientY - box.top - 60, 0, box.height - tip.offsetHeight) + "px";
  }
  unhover() { el("tooltip").hidden = true; el("cursor")?.replaceChildren(); }
}
