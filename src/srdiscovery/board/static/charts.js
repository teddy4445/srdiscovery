// Small SVG chart kit for the board (no dependencies).
// Marks follow one spec: 2px lines, >=8px dots with a 2px surface ring, hairline grid,
// a crosshair tooltip on line charts and per-mark tooltips on dots. Text never wears a
// series colour; every value shown in a tooltip is also in a table elsewhere on the page.

const SVG = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, parent = null) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export const SERIES = ["--series-1", "--series-2", "--series-3", "--series-4",
  "--series-5", "--series-6", "--series-7", "--series-8"];

// ---------------------------------------------------------------- number formatting
export function fmt(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toLocaleString(undefined, { maximumFractionDigits: 6 });
}

function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) { hi = lo + 1; lo = lo - 1; }
  const span = hi - lo, step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const t0 = Math.ceil(lo / step) * step, out = [];
  for (let t = t0; t <= hi + step * 1e-9; t += step) out.push(Number(t.toPrecision(12)));
  return out;
}

function logTicks(lo, hi) {
  const inRange = t => t >= lo / 1.0001 && t <= hi * 1.0001;
  for (const mults of [[1], [1, 3], [1, 2, 5], [1, 1.5, 2, 3, 5, 7]]) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const m of mults) out.push(Number((m * 10 ** e).toPrecision(6)));
    const ticks = out.filter(inRange);
    if (ticks.length >= 2) return ticks.length > 7 ? ticks.filter((_, i) => i % 2 === 0) : ticks;
  }
  return [lo, hi].map(v => Number(v.toPrecision(2)));
}

function intTicks(lo, hi, n = 6) {
  return [...new Set(niceTicks(lo, hi, n).map(Math.round))].filter(t => t >= lo && t <= hi);
}

function scale(d0, d1, r0, r1, log = false) {
  if (log) {
    const a = Math.log10(d0), b = Math.log10(d1);
    return v => r0 + (Math.log10(Math.max(v, 1e-300)) - a) / ((b - a) || 1) * (r1 - r0);
  }
  return v => r0 + (v - d0) / ((d1 - d0) || 1) * (r1 - r0);
}

// ---------------------------------------------------------------- shared frame
function frame(container, { height = 240, xLabel = "", yLabel = "" } = {}) {
  container.replaceChildren();
  container.classList.add("relative");
  const width = Math.max(260, container.clientWidth || 480);
  const m = { l: 56, r: 16, t: 12, b: 38 };
  const svg = el("svg", { width, height, viewBox: `0 0 ${width} ${height}`, class: "block select-none",
    role: "img" }, container);
  const tip = document.createElement("div");
  tip.className = "viz-tip hidden";
  container.appendChild(tip);
  const W = width - m.l - m.r, H = height - m.t - m.b;
  if (xLabel) el("text", { x: m.l + W / 2, y: height - 4, "text-anchor": "middle", class: "viz-axis-title" }, svg).textContent = xLabel;
  if (yLabel) el("text", { x: 12, y: m.t + H / 2, transform: `rotate(-90 12 ${m.t + H / 2})`, "text-anchor": "middle", class: "viz-axis-title" }, svg).textContent = yLabel;
  return { svg, tip, m, W, H, width, height };
}

// Tick labels with just enough decimals to tell neighbours apart.
function tickFmt(ticks) {
  if (ticks.length < 2) return v => fmt(v);
  const step = Math.min(...ticks.slice(1).map((t, i) => Math.abs(t - ticks[i])).filter(d => d > 0));
  const span = Math.max(...ticks.map(Math.abs));
  if (!Number.isFinite(step) || span >= 1e5 || span < 1e-3) return v => fmt(v);
  const dec = Math.max(0, Math.min(8, Math.ceil(-Math.log10(step) + 1e-9)));
  return v => v.toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec });
}

function axes(f, xs, ys, xt, yt, { yFmt = null, xFmt = fmt, xCats = null } = {}) {
  const { svg, m, W, H } = f;
  const logLike = yt.length > 1 && yt.every(v => v > 0) && yt[yt.length - 1] / yt[0] >= 50;
  yFmt = yFmt || (logLike ? fmt : tickFmt(yt));
  const g = el("g", {}, svg);
  for (const t of yt) {
    const y = ys(t);
    el("line", { x1: m.l, x2: m.l + W, y1: y, y2: y, class: "viz-grid" }, g);
    el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", class: "viz-tick" }, g).textContent = yFmt(t);
  }
  el("line", { x1: m.l, x2: m.l + W, y1: m.t + H, y2: m.t + H, class: "viz-baseline" }, g);
  if (xCats) {
    xCats.forEach((c, i) => {
      el("text", { x: xs(i), y: m.t + H + 16, "text-anchor": "middle", class: "viz-tick" }, g).textContent = c;
    });
  } else {
    for (const t of xt) el("text", { x: xs(t), y: m.t + H + 16, "text-anchor": "middle", class: "viz-tick" }, g).textContent = xFmt(t);
  }
}

function showTip(f, x, y, rows, title) {
  const { tip } = f;
  tip.replaceChildren();
  if (title) {
    const t = document.createElement("div");
    t.className = "viz-tip-title";
    t.textContent = title;
    tip.appendChild(t);
  }
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "viz-tip-row";
    if (r.color) {
      const key = document.createElement("span");
      key.className = "viz-tip-key";
      key.style.background = r.color;
      row.appendChild(key);
    }
    const v = document.createElement("strong");
    v.textContent = r.value;
    const l = document.createElement("span");
    l.className = "viz-tip-label";
    l.textContent = r.label;
    row.append(v, l);
    tip.appendChild(row);
  }
  tip.classList.remove("hidden");
  const cw = f.width, tw = tip.offsetWidth;
  tip.style.left = `${Math.min(Math.max(x + 12, 0), cw - tw - 4)}px`;
  tip.style.top = `${Math.max(y - 12, 0)}px`;
}

function hideTip(f) { f.tip.classList.add("hidden"); }

function extent(vals, log) {
  const v = vals.filter(x => x !== null && Number.isFinite(x) && (!log || x > 0));
  if (!v.length) return [log ? 1e-3 : 0, 1];
  let lo = Math.min(...v), hi = Math.max(...v);
  if (log) return [lo / 1.5, hi * 1.5];
  const pad = (hi - lo) * 0.06 || Math.abs(hi) * 0.1 || 1;
  return [lo - pad, hi + pad];
}

function legend(container, items, mark = "line") {
  if (items.length < 2) return;
  const lg = document.createElement("div");
  lg.className = "viz-legend";
  for (const it of items) {
    const s = document.createElement("span");
    s.className = "viz-legend-item";
    const k = document.createElement("span");
    k.className = mark === "line" ? "viz-key-line" : "viz-key-dot";
    k.style.background = it.color;
    const t = document.createElement("span");
    t.textContent = it.name;
    s.append(k, t);
    lg.appendChild(s);
  }
  container.prepend(lg);
}

// ---------------------------------------------------------------- line chart
// series: [{name, color, points: [{x, y}]}]
export function lineChart(container, { series, xLabel = "step", yLabel = "", logY = false,
  height = 220, endLabels = true } = {}) {
  const f = frame(container, { height, xLabel, yLabel });
  const all = series.flatMap(s => s.points);
  const useLog = logY && all.some(p => p.y > 0);
  const [x0, x1] = [Math.min(...all.map(p => p.x), 0), Math.max(...all.map(p => p.x), 1)];
  const [y0, y1] = extent(all.map(p => p.y), useLog);
  const xs = scale(x0, x1, f.m.l, f.m.l + f.W);
  const ys = scale(y0, y1, f.m.t + f.H, f.m.t, useLog);
  axes(f, xs, ys, intTicks(x0, x1, 6), useLog ? logTicks(y0, y1) : niceTicks(y0, y1, 4),
    { xFmt: v => String(v) });
  for (const s of series) {
    const pts = s.points.filter(p => p.y !== null && Number.isFinite(p.y) && (!useLog || p.y > 0));
    if (!pts.length) continue;
    let d = "", prevSeg = null;
    for (const p of pts) {
      const seg = p.segment ?? 0;
      d += `${prevSeg === null || seg !== prevSeg ? "M" : "L"}${xs(p.x).toFixed(1)},${ys(p.y).toFixed(1)}`;
      prevSeg = seg;
    }
    el("path", { d, class: "viz-line", stroke: s.color }, f.svg);
    const last = pts[pts.length - 1];
    el("circle", { cx: xs(last.x), cy: ys(last.y), r: 4, fill: s.color, class: "viz-dot" }, f.svg);
    if (endLabels && series.length <= 4 && series.length > 1) {
      el("text", { x: Math.min(xs(last.x) + 6, f.m.l + f.W - 2), y: ys(last.y) - 7, class: "viz-label",
        "text-anchor": xs(last.x) > f.m.l + f.W - 60 ? "end" : "start" }, f.svg).textContent = s.name;
    }
  }
  // crosshair + one tooltip listing every series at the nearest step
  const cross = el("line", { y1: f.m.t, y2: f.m.t + f.H, class: "viz-crosshair hidden" }, f.svg);
  const hit = el("rect", { x: f.m.l, y: f.m.t, width: f.W, height: f.H, fill: "transparent" }, f.svg);
  const steps = [...new Set(all.map(p => p.x))].sort((a, b) => a - b);
  hit.addEventListener("pointermove", ev => {
    const r = f.svg.getBoundingClientRect();
    const px = ev.clientX - r.left;
    let best = steps[0];
    for (const s of steps) if (Math.abs(xs(s) - px) < Math.abs(xs(best) - px)) best = s;
    cross.setAttribute("x1", xs(best)); cross.setAttribute("x2", xs(best));
    cross.classList.remove("hidden");
    const rows = series.map(s => {
      const p = [...s.points].reverse().find(q => q.x === best);
      return { color: s.color, value: p ? fmt(p.y) : "–", label: s.name };
    });
    showTip(f, xs(best), ev.clientY - r.top, rows, `${xLabel} ${best}`);
  });
  hit.addEventListener("pointerleave", () => { cross.classList.add("hidden"); hideTip(f); });
  legend(container, series.map(s => ({ name: s.name, color: s.color })), "line");
}

// ---------------------------------------------------------------- scatter
// points: [{x, y, label, highlight}] ; frontier: [{x, y}] drawn as a step line
export function scatterChart(container, { points, frontier = null, xLabel = "", yLabel = "",
  logY = false, height = 240, onClick = null } = {}) {
  const f = frame(container, { height, xLabel, yLabel });
  const pts = points.filter(p => p.y !== null && Number.isFinite(p.y) && (!logY || p.y > 0));
  const [x0, x1] = extent(pts.map(p => p.x), false);
  const [y0, y1] = extent(pts.map(p => p.y), logY);
  const xs = scale(x0, x1, f.m.l, f.m.l + f.W);
  const ys = scale(y0, y1, f.m.t + f.H, f.m.t, logY);
  const intX = pts.every(p => Number.isInteger(p.x));
  axes(f, xs, ys, intX ? intTicks(x0, x1, 6) : niceTicks(x0, x1, 6),
    logY ? logTicks(y0, y1) : niceTicks(y0, y1, 4), { xFmt: v => (intX ? String(v) : fmt(v)) });
  const c1 = cssVar("--series-1"), muted = cssVar("--muted-mark");
  if (frontier && frontier.length > 1) {
    const fr = frontier.filter(p => Number.isFinite(p.y) && (!logY || p.y > 0));
    let d = "";
    fr.forEach((p, i) => { d += i ? `H${xs(p.x).toFixed(1)}V${ys(p.y).toFixed(1)}` : `M${xs(p.x).toFixed(1)},${ys(p.y).toFixed(1)}`; });
    el("path", { d, class: "viz-line viz-frontier", stroke: c1 }, f.svg);
  }
  const ordered = [...pts].sort((a, b) => (a.highlight ? 1 : 0) - (b.highlight ? 1 : 0));
  for (const p of ordered) {
    const g = el("g", { class: "viz-pt", tabindex: 0 }, f.svg);
    el("circle", { cx: xs(p.x), cy: ys(p.y), r: 12, fill: "transparent" }, g);       // hit area
    el("circle", { cx: xs(p.x), cy: ys(p.y), r: p.highlight ? 6 : 4,
      fill: p.highlight ? c1 : (p.onFront ? c1 : muted), class: "viz-dot",
      "fill-opacity": p.highlight || p.onFront ? 1 : 0.7 }, g);
    const enter = ev => {
      const r = f.svg.getBoundingClientRect();
      showTip(f, xs(p.x), (ev.clientY ?? r.top + ys(p.y)) - r.top,
        [{ value: fmt(p.y), label: yLabel }, { value: fmt(p.x), label: xLabel }], p.label);
    };
    g.addEventListener("pointerenter", enter);
    g.addEventListener("focus", enter);
    g.addEventListener("pointerleave", () => hideTip(f));
    g.addEventListener("blur", () => hideTip(f));
    if (onClick) { g.style.cursor = "pointer"; g.addEventListener("click", () => onClick(p)); }
  }
  const sel = pts.find(p => p.highlight);
  if (sel) {
    el("text", { x: xs(sel.x) + 9, y: ys(sel.y) - 9, class: "viz-label",
      "text-anchor": xs(sel.x) > f.m.l + f.W - 80 ? "end" : "start" }, f.svg).textContent = "selected";
  }
}

// ---------------------------------------------------------------- strip plot
// categories: [string] ; points: [{cat, y, label, id}] ; median tick per category
export function stripChart(container, { categories, points, yLabel = "", xLabel = "",
  height = 260, logY = false, onClick = null } = {}) {
  const f = frame(container, { height, xLabel, yLabel });
  const pts = points.filter(p => p.y !== null && Number.isFinite(p.y) && (!logY || p.y > 0));
  const [y0, y1] = extent(pts.map(p => p.y), logY);
  const n = Math.max(categories.length, 1);
  const band = f.W / n;
  const xs = i => f.m.l + band * (i + 0.5);
  const ys = scale(y0, y1, f.m.t + f.H, f.m.t, logY);
  axes(f, xs, ys, [], logY ? logTicks(y0, y1) : niceTicks(y0, y1, 4), { xCats: categories });
  const c1 = cssVar("--series-1");
  categories.forEach((cat, i) => {
    const vals = pts.filter(p => p.cat === cat).map(p => p.y).sort((a, b) => a - b);
    if (!vals.length) return;
    const med = vals.length % 2 ? vals[(vals.length - 1) / 2] : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2;
    const w = Math.min(band * 0.6, 48);
    el("line", { x1: xs(i) - w / 2, x2: xs(i) + w / 2, y1: ys(med), y2: ys(med), class: "viz-median" }, f.svg);
  });
  const jitter = id => { let h = 0; for (const ch of String(id)) h = (h * 31 + ch.charCodeAt(0)) | 0; return ((h % 1000) / 1000 - 0.5); };
  for (const p of pts) {
    const i = categories.indexOf(p.cat);
    if (i < 0) continue;
    const cx = xs(i) + jitter(p.id) * Math.min(band * 0.4, 28);
    const g = el("g", { class: "viz-pt", tabindex: 0 }, f.svg);
    el("circle", { cx, cy: ys(p.y), r: 12, fill: "transparent" }, g);
    el("circle", { cx, cy: ys(p.y), r: 4.5, fill: c1, class: "viz-dot" }, g);
    const enter = ev => {
      const r = f.svg.getBoundingClientRect();
      showTip(f, cx, (ev.clientY ?? r.top + ys(p.y)) - r.top, [{ value: fmt(p.y), label: yLabel }], p.label);
    };
    g.addEventListener("pointerenter", enter);
    g.addEventListener("focus", enter);
    g.addEventListener("pointerleave", () => hideTip(f));
    g.addEventListener("blur", () => hideTip(f));
    if (onClick) { g.style.cursor = "pointer"; g.addEventListener("click", () => onClick(p)); }
  }
}
