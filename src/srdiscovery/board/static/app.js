// srdiscovery board: one page, two tabs (Overview, Trials) and a trial drawer.
// Untrusted strings (equations, conditions, paths) are always inserted with textContent.
import { cssVar, fmt, lineChart, scatterChart, stripChart } from "./charts.js";

const $ = sel => document.querySelector(sel);
const state = {
  info: null, runs: [], runId: null, run: null, trials: [], live: [],
  tab: "overview", metric: null, axis: null, logY: true,
  filter: { text: "", status: "all" }, sort: { key: "index", dir: 1 },
  drawer: null, drawerData: null, runFilter: "",
};

// ------------------------------------------------------------------ helpers
function h(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    n.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return n;
}

async function api(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

const enc = id => id.split("/").map(encodeURIComponent).join("/");

function ago(ts) {
  if (!ts) return "–";
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return `${Math.round(s)} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

function duration(s) {
  if (s === null || s === undefined) return "–";
  if (s < 60) return `${s.toFixed(1)} s`;
  if (s < 3600) return `${(s / 60).toFixed(1)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

const STATUS = {
  completed: { label: "Completed", cls: "st-good", icon: "✓" },
  running: { label: "Running", cls: "st-run", icon: "●" },
  failed: { label: "Failed", cls: "st-critical", icon: "✕" },
  timed_out: { label: "Timed out", cls: "st-serious", icon: "⏱" },
  interrupted: { label: "Interrupted", cls: "st-warning", icon: "!" },
  partial: { label: "Partial", cls: "st-warning", icon: "◐" },
  planned: { label: "Planned", cls: "st-neutral", icon: "○" },
  unavailable: { label: "Unavailable", cls: "st-neutral", icon: "–" },
  incomplete: { label: "Incomplete", cls: "st-warning", icon: "!" },
};
const STATUS_ORDER = ["completed", "running", "failed", "timed_out", "interrupted", "planned", "unavailable"];

function pill(status) {
  const s = STATUS[status] || { label: status || "unknown", cls: "st-neutral", icon: "?" };
  return h("span", { class: `pill ${s.cls}` }, h("span", { "aria-hidden": "true" }, s.icon), s.label);
}

function card(title, ...body) {
  return h("section", { class: "card" }, title ? h("h3", { class: "card-title" }, title) : null, ...body);
}

function condText(c) {
  return Object.entries(c || {}).map(([k, v]) => `${k}=${v}`).join(" · ");
}

function metricLabel(key) {
  if (!key) return "";
  const [metric, split, scope, target] = key.split("|");
  return `${metric} · ${split} · ${target}${scope && scope !== "observed_label" ? ` (${scope})` : ""}`;
}

function metricKeys(trials) {
  const keys = new Set();
  for (const t of trials) for (const k of Object.keys(t.metrics || {})) keys.add(k);
  const rank = k => {
    const [m, split] = k.split("|");
    return (split === "test" ? 0 : split === "validation" ? 1 : 2) * 10 +
      (["r2", "nmse", "rmse", "rollout_nmse", "structure_recovered"].indexOf(m) + 1 || 9);
  };
  return [...keys].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

// ------------------------------------------------------------------ routing
function parseHash() {
  const m = location.hash.match(/^#\/run\/(.+?)(?:\/~(overview|trials))?(?:\/~trial\/([^/]+))?$/);
  if (!m) return { runId: null };
  return { runId: decodeURIComponent(m[1]), tab: m[2] || "overview", trial: m[3] ? decodeURIComponent(m[3]) : null };
}

function setHash(runId, tab = state.tab, trial = null) {
  const h0 = `#/run/${encodeURIComponent(runId)}/~${tab}${trial ? `/~trial/${encodeURIComponent(trial)}` : ""}`;
  if (location.hash !== h0) location.hash = h0;
}

function setMode(mode) {
  state.mode = mode;
  const docs = mode === "docs";
  $("#runs-aside").classList.toggle("hidden", docs);
  $("#main").classList.toggle("hidden", docs);
  $("#docs-aside").classList.toggle("hidden", !docs);
  $("#docs-aside").classList.toggle("flex", docs);
  $("#docs-main").classList.toggle("hidden", !docs);
  $("#nav-runs").classList.toggle("seg-btn-active", !docs);
  $("#nav-docs").classList.toggle("seg-btn-active", docs);
  if (docs) closeDrawer(false);
}

async function route() {
  const dm = location.hash.match(/^#\/docs\/([^:]*)(?:::(.+))?$/);
  if (dm) {
    setMode("docs");
    await showDoc(decodeURIComponent(dm[1]) || "index.md", dm[2] ? decodeURIComponent(dm[2]) : null);
    return;
  }
  setMode("runs");
  if (state.lastRunHash && (location.hash === "#/" || location.hash === "")) {
    location.hash = state.lastRunHash;
    return;
  }
  const r = parseHash();
  if (!r.runId) {
    if (state.runs.length) return setHash(state.runs[0].id, "overview");
    document.title = "srdiscovery board";
    $("#empty").classList.remove("hidden");
    $("#run").classList.add("hidden");
    return;
  }
  state.lastRunHash = location.hash;
  const changed = r.runId !== state.runId;
  state.runId = r.runId;
  state.tab = r.tab;
  if (changed) { state.metric = null; state.axis = null; await loadRun(); }
  renderRunList();
  renderRun();
  if (r.trial) openDrawer(r.trial); else closeDrawer(false);
}

// ------------------------------------------------------------------ data
async function loadRuns() {
  state.runs = await api("/api/runs");
  renderRunList();
}

async function loadRun() {
  if (!state.runId) return;
  try {
    const [run, trials] = await Promise.all([
      api(`/api/runs/${enc(state.runId)}`), api(`/api/runs/${enc(state.runId)}/trials`)]);
    state.run = run; state.trials = trials;
    state.live = run.counts?.running ? await api(`/api/runs/${enc(state.runId)}/live`) : [];
  } catch (e) {
    state.run = null; state.trials = []; state.live = [];
  }
}

// ------------------------------------------------------------------ run list
function renderRunList() {
  const nav = $("#runs");
  const q = state.runFilter.toLowerCase();
  const runs = state.runs.filter(r => !q || r.name.toLowerCase().includes(q) || r.id.toLowerCase().includes(q));
  $("#run-count").textContent = `(${runs.length})`;
  nav.replaceChildren(...runs.map(r => {
    const done = (r.counts.completed || 0) + (r.counts.failed || 0) + (r.counts.timed_out || 0);
    const total = r.n_trials - (r.counts.unavailable || 0);
    const pct = total ? Math.round(100 * done / total) : 0;
    return h("a", { href: `#/run/${encodeURIComponent(r.id)}/~overview`,
      class: `run-item ${r.id === state.runId ? "run-item-active" : ""}` },
      h("div", { class: "flex items-center gap-2" },
        h("span", { class: "truncate font-medium" }, r.name),
        h("span", { class: "ml-auto shrink-0" }, pill(r.status))),
      h("div", { class: "mt-0.5 flex items-center gap-2 text-xs text-ink-2" },
        h("span", { class: "truncate font-mono" }, r.id),
        h("span", { class: "ml-auto shrink-0" }, ago(r.updated))),
      r.kind === "study" ? h("div", { class: "mt-1.5 flex items-center gap-2" },
        h("div", { class: "meter" }, h("div", { class: "meter-fill", style: `width:${pct}%` })),
        h("span", { class: "shrink-0 text-[11px] tabular-nums text-ink-2" }, `${done}/${total}`)) : null);
  }));
  if (!runs.length) nav.appendChild(h("p", { class: "px-2 text-sm text-ink-2" }, "No runs found."));
}

// ------------------------------------------------------------------ run view
function renderRun() {
  const run = state.run;
  if (!run) {
    $("#empty").classList.remove("hidden");
    $("#run").classList.add("hidden");
    return;
  }
  $("#empty").classList.add("hidden");
  $("#run").classList.remove("hidden");
  $("#run-name").textContent = run.name;
  if (state.mode !== "docs") document.title = `${run.name} · srdiscovery board`;
  $("#run-status").replaceChildren(pill(run.status));
  $("#run-kind").textContent = run.kind === "study" ? `study${run.profile ? ` · ${run.profile}` : ""}` : "fit";
  const meta = [`${run.id}`, `updated ${ago(run.updated)}`];
  if (run.environment?.git_commit) meta.push(`commit ${run.environment.git_commit.slice(0, 8)}`);
  if (run.environment?.package_version) meta.push(`srdiscovery ${run.environment.package_version}`);
  $("#run-meta").textContent = meta.join("  ·  ");
  const rep = $("#run-report");
  if (run.report) { rep.href = `/api/runs/${enc(run.id)}/files/${run.report}`; rep.classList.remove("hidden"); }
  else rep.classList.add("hidden");
  const trialsTab = document.querySelector('[data-tab="trials"]');
  trialsTab.classList.toggle("hidden", run.kind !== "study");
  if (run.kind !== "study" && state.tab === "trials") state.tab = "overview";
  document.querySelectorAll("[data-tab]").forEach(b => b.classList.toggle("tab-active", b.dataset.tab === state.tab));
  $("#tab-overview").classList.toggle("hidden", state.tab !== "overview");
  $("#tab-trials").classList.toggle("hidden", state.tab !== "trials");
  const keys = metricKeys(state.trials);
  if (!state.metric || !keys.includes(state.metric)) state.metric = keys[0] || null;
  const axes = (run.axes || []).filter(a => new Set(state.trials.map(t => String(t.condition[a]))).size > 1);
  if (!state.axis || !axes.includes(state.axis)) state.axis = axes[0] || null;
  if (state.tab === "overview") renderOverview(keys, axes); else renderTrials(keys);
}

function tiles(run) {
  const c = run.counts || {};
  const runtimes = state.trials.map(t => t.runtime_seconds).filter(v => v !== null && v !== undefined);
  const items = run.kind === "study" ? [
    ["Trials", run.n_trials],
    ["Completed", c.completed || 0],
    ["Running", c.running || 0],
    ["Failed or timed out", (c.failed || 0) + (c.timed_out || 0)],
    ["Compute time", duration(runtimes.reduce((a, b) => a + b, 0))],
  ] : [
    ["Status", (STATUS[run.status] || {}).label || run.status],
    ["Complexity", fmt(state.trials[0]?.complexity)],
    ["Search time", duration(state.trials[0]?.runtime_seconds)],
  ];
  return h("div", { class: "grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5" },
    items.map(([label, value]) => h("div", { class: "card py-3" },
      h("div", { class: "text-xs text-ink-2" }, label),
      h("div", { class: "mt-1 text-2xl font-semibold tracking-tight" }, String(value)))));
}

function statusBar(run) {
  const c = run.counts || {};
  const total = Object.values(c).reduce((a, b) => a + b, 0) || 1;
  const segs = STATUS_ORDER.filter(s => c[s]);
  return card("Progress",
    h("div", { class: "segbar", role: "img", "aria-label": segs.map(s => `${STATUS[s].label} ${c[s]}`).join(", ") },
      segs.map(s => h("div", { class: `segbar-seg seg-${s}`, style: `flex-grow:${c[s] / total}`,
        title: `${STATUS[s].label}: ${c[s]}` }))),
    h("div", { class: "mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm" },
      segs.map(s => h("span", { class: "flex items-center gap-1.5" },
        h("span", { class: `h-2.5 w-2.5 rounded-sm seg-${s}` }),
        h("span", { class: "text-ink-2" }, STATUS[s].label),
        h("strong", { class: "tabular-nums" }, String(c[s]))))));
}

function liveCard() {
  if (!state.live.length) return null;
  const grid = h("div", { class: "grid gap-4 md:grid-cols-2" });
  for (const t of state.live) {
    const box = h("div", { class: "rounded-md border border-line p-3" },
      h("div", { class: "mb-1 flex items-center gap-2 text-xs" },
        h("button", { class: "shrink-0 whitespace-nowrap font-mono font-medium text-accent hover:underline",
          onclick: () => setHash(state.runId, state.tab, t.trial_id) }, t.trial_id),
        h("span", { class: "shrink-0 rounded bg-page px-1.5 py-0.5 text-ink-2" }, t.stage || "starting"),
        h("span", { class: "truncate text-ink-2" }, condText(t.condition))));
    const chartBox = h("div");
    box.appendChild(chartBox);
    grid.appendChild(box);
    const targets = Object.entries(t.trace || {});
    requestAnimationFrame(() => {
      if (!targets.length) { chartBox.appendChild(h("p", { class: "py-6 text-center text-sm text-ink-2" }, "Waiting for search events…")); return; }
      const [target, tr] = targets[targets.length - 1];
      lineChart(chartBox, { series: [{ name: `best (${target})`, color: cssVar("--series-1"),
        points: tr.points.map(p => ({ x: p.step, y: p.best, segment: p.segment })) }],
        yLabel: "best objective", logY: state.logY, height: 170 });
    });
  }
  return card(`Running now (${state.live.length})`, grid);
}

function metricControls(keys, axes, onChange, { withAxis = true } = {}) {
  const sel = (label, value, options, set, fmtOpt = x => x) => h("label", { class: "flex items-center gap-2 text-sm" },
    h("span", { class: "text-ink-2" }, label),
    h("select", { class: "select", onchange: e => { set(e.target.value); onChange(); } },
      options.map(o => { const op = h("option", { value: o }, fmtOpt(o)); if (o === value) op.selected = true; return op; })));
  return h("div", { class: "flex flex-wrap items-center gap-4" },
    keys.length ? sel("Metric", state.metric, keys, v => { state.metric = v; }, metricLabel) : null,
    withAxis && axes.length ? sel("Group by", state.axis, axes, v => { state.axis = v; }) : null,
    h("label", { class: "flex items-center gap-2 text-sm text-ink-2" },
      h("input", { type: "checkbox", checked: state.logY, onchange: e => { state.logY = e.target.checked; onChange(); } }),
      "Log scale"));
}

function renderOverview(keys, axes) {
  const root = $("#tab-overview");
  const run = state.run;
  const parts = [tiles(run)];
  if (run.kind === "study") {
    parts.push(statusBar(run));
    const lc = liveCard();
    if (lc) parts.push(lc);
    if (state.metric) {
      const chart = h("div", { class: "mt-4" });
      parts.push(card("Results by condition",
        metricControls(keys, axes, () => renderRun()), chart,
        h("p", { class: "mt-2 text-xs text-ink-2" },
          "One dot per completed trial (seed); the bar marks the median. Click a dot to open the trial.")));
      requestAnimationFrame(() => drawStrip(chart));
    }
    parts.push(configCard(run));
    root.replaceChildren(...parts);
  } else {
    const lc = liveCard();
    if (lc) parts.push(lc);
    const body = h("div", { class: "space-y-5" });
    parts.push(body, configCard(run));
    root.replaceChildren(...parts);
    loadTrialInto(body, "fit");
  }
}

function drawStrip(container) {
  const axis = state.axis;
  const done = state.trials.filter(t => t.status === "completed" && t.metrics && state.metric in t.metrics);
  const cats = axis ? [...new Set(state.trials.map(t => String(t.condition[axis])))] : ["all"];
  const points = done.map(t => ({ cat: axis ? String(t.condition[axis]) : "all", y: t.metrics[state.metric],
    id: t.trial_id, label: `${t.trial_id} · seed ${t.seed}` }));
  if (!points.length) { container.replaceChildren(h("p", { class: "py-8 text-center text-sm text-ink-2" }, "No completed trials report this metric yet.")); return; }
  const m = state.metric.split("|")[0];
  const logOk = state.logY && points.every(p => p.y > 0) && !["r2", "structure_recovered"].includes(m);
  stripChart(container, { categories: cats, points, yLabel: metricLabel(state.metric), xLabel: axis || "",
    logY: logOk, onClick: p => setHash(state.runId, state.tab, p.id) });
}

function configCard(run) {
  const blocks = [];
  if (run.spec) blocks.push(details("Study / fit settings", run.spec));
  if (run.environment) blocks.push(details("Environment", run.environment));
  if (run.history?.length) blocks.push(details("History", run.history));
  return blocks.length ? card("Configuration", ...blocks) : null;
}

function details(title, obj) {
  return h("details", { class: "group border-t border-line py-2 first:border-t-0" },
    h("summary", { class: "cursor-pointer text-sm text-ink-2 hover:text-ink" }, title),
    h("pre", { class: "mt-2 max-h-96 overflow-auto rounded bg-page p-3 font-mono text-xs" }, JSON.stringify(obj, null, 2)));
}

// ------------------------------------------------------------------ trials tab
function renderTrials(keys) {
  const root = $("#tab-trials");
  const axes = state.run.axes || [];
  const f = state.filter;
  const statuses = ["all", ...STATUS_ORDER.filter(s => state.trials.some(t => t.status === s))];
  const rows = state.trials.filter(t =>
    (f.status === "all" || t.status === f.status) &&
    (!f.text || `${t.trial_id} ${condText(t.condition)} ${t.equation || ""}`.toLowerCase().includes(f.text.toLowerCase())));
  const val = (t, k) => k === "metric" ? t.metrics?.[state.metric] : k.startsWith("c:") ? t.condition[k.slice(2)] : t[k];
  rows.sort((a, b) => {
    const x = val(a, state.sort.key), y = val(b, state.sort.key);
    if (x === y) return 0;
    if (x === undefined || x === null) return 1;
    if (y === undefined || y === null) return -1;
    return (x > y ? 1 : -1) * state.sort.dir;
  });
  const cols = [["status", "Status"], ["trial_id", "Trial"], ...axes.map(a => [`c:${a}`, a]), ["seed", "Seed"],
    ["equation", "Selected equation"], ["complexity", "Complexity"], ["metric", metricLabel(state.metric) || "metric"],
    ["runtime_seconds", "Time"]];
  const th = ([k, label]) => h("th", { class: "th", onclick: () => {
    state.sort = { key: k, dir: state.sort.key === k ? -state.sort.dir : 1 }; renderRun(); } },
    label, state.sort.key === k ? (state.sort.dir > 0 ? " ▲" : " ▼") : "");
  const table = h("table", { class: "w-full text-sm" },
    h("thead", {}, h("tr", {}, cols.map(th))),
    h("tbody", {}, rows.map(t => h("tr", { class: "tr", tabindex: 0,
      onclick: () => setHash(state.runId, "trials", t.trial_id),
      onkeydown: e => { if (e.key === "Enter") setHash(state.runId, "trials", t.trial_id); } },
      h("td", { class: "td" }, pill(t.status)),
      h("td", { class: "td font-mono text-xs" }, t.trial_id),
      axes.map(a => h("td", { class: "td" }, String(t.condition[a] ?? "–"))),
      h("td", { class: "td tabular-nums" }, String(t.seed ?? "–")),
      h("td", { class: "td max-w-md truncate font-mono text-xs", title: t.equation || t.reason || "" },
        t.equation || (t.status === "running" ? `stage: ${t.stage || "–"}` : t.reason || "–")),
      h("td", { class: "td tabular-nums" }, fmt(t.complexity)),
      h("td", { class: "td tabular-nums" }, fmt(t.metrics?.[state.metric])),
      h("td", { class: "td tabular-nums" }, duration(t.runtime_seconds))))));
  root.replaceChildren(
    h("div", { class: "mb-3 flex flex-wrap items-center gap-4" },
      h("input", { type: "search", placeholder: "Filter by id, condition or equation", value: f.text,
        class: "w-72 rounded-md border border-line bg-surface px-2.5 py-1.5 text-sm outline-none focus:border-accent",
        oninput: e => { f.text = e.target.value; renderTrialsDebounced(); } }),
      h("label", { class: "flex items-center gap-2 text-sm" }, h("span", { class: "text-ink-2" }, "Status"),
        h("select", { class: "select", onchange: e => { f.status = e.target.value; renderRun(); } },
          statuses.map(s => { const o = h("option", { value: s }, s === "all" ? "All" : STATUS[s].label); if (s === f.status) o.selected = true; return o; }))),
      metricControls(keys, [], () => renderRun(), { withAxis: false }),
      h("span", { class: "ml-auto text-xs text-ink-2" }, `${rows.length} of ${state.trials.length} trials`)),
    h("div", { class: "card overflow-x-auto p-0" }, table));
  const input = root.querySelector('input[type="search"]');
  if (document.activeElement?.dataset?.keep === "trial-filter" || f._focus) { input.focus(); input.setSelectionRange(f.text.length, f.text.length); }
  input.dataset.keep = "trial-filter";
}
let _rt = null;
function renderTrialsDebounced() { clearTimeout(_rt); _rt = setTimeout(() => { state.filter._focus = true; renderRun(); state.filter._focus = false; }, 150); }

// ------------------------------------------------------------------ trial detail
async function loadTrialInto(container, trialId) {
  let d;
  try { d = await api(`/api/runs/${enc(state.runId)}/trials/${encodeURIComponent(trialId)}`); }
  catch (e) { container.replaceChildren(h("p", { class: "text-sm text-ink-2" }, "Trial not found.")); return null; }
  container.replaceChildren(...trialBlocks(d));
  requestAnimationFrame(() => drawTrialCharts(container, d));
  return d;
}

function trialBlocks(d) {
  const out = [];
  if (Object.keys(d.condition || {}).length || d.seed !== null && d.seed !== undefined) out.push(h("div", { class: "flex flex-wrap gap-x-6 gap-y-1 text-sm" },
    Object.entries(d.condition || {}).map(([k, v]) => h("span", {}, h("span", { class: "text-ink-2" }, `${k} `), String(v))),
    d.seed !== null && d.seed !== undefined ? h("span", {}, h("span", { class: "text-ink-2" }, "seed "), String(d.seed)) : null,
    d.runtime_seconds ? h("span", {}, h("span", { class: "text-ink-2" }, "time "), duration(d.runtime_seconds)) : null,
    d.stage && d.status !== "completed" ? h("span", {}, h("span", { class: "text-ink-2" }, "stage "), d.stage) : null));
  if (d.equation) {
    const copy = h("button", { class: "text-xs text-accent hover:underline", onclick: () => {
      navigator.clipboard?.writeText(d.latex || d.equation); copy.textContent = "Copied"; setTimeout(() => { copy.textContent = "Copy LaTeX"; }, 1200); } }, "Copy LaTeX");
    out.push(card("Selected equation",
      h("div", { class: "overflow-x-auto rounded-md bg-page p-3 font-mono text-sm" }, d.equation),
      h("div", { class: "mt-2 flex items-center gap-3 text-xs text-ink-2" },
        h("span", {}, `complexity ${fmt(d.complexity)}`), copy)));
  }
  if (d.error) {
    out.push(card("Error",
      h("p", { class: "text-sm" }, d.error.error || ""),
      d.error.traceback ? h("pre", { class: "mt-2 max-h-72 overflow-auto rounded bg-page p-3 font-mono text-xs" }, d.error.traceback) : null));
  }
  for (const target of Object.keys(d.trace || {})) {
    out.push(card(`Search convergence · ${target}`,
      h("div", { class: "mb-2 text-xs text-ink-2" }, [d.trace[target].engine, d.trace[target].termination && `stopped: ${d.trace[target].termination}`].filter(Boolean).join(" · ")),
      h("div", { "data-chart": `trace:${target}` })));
  }
  const targets = [...new Set((d.candidates || []).map(c => c.target))];
  for (const target of targets) {
    out.push(card(`Candidates · ${target}`,
      h("div", { class: "text-xs text-ink-2" }, "Validation objective against complexity. The selected equation is enlarged; blue dots form the Pareto front."),
      h("div", { "data-chart": `pareto:${target}`, class: "mt-2" }),
      candidateTable(d.candidates.filter(c => c.target === target))));
  }
  if (d.metric_records?.length) out.push(card("Metrics", metricsTable(d.metric_records)));
  if (d.details) out.push(card("Workflow details", details("Show JSON", d.details)));
  if (d.seeds) out.push(card("Provenance", details("Seeds and data condition", { seeds: d.seeds, data_condition_id: d.data_condition_id, path: d.path })));
  return out;
}

function frontier(cands) {
  const pts = cands.filter(c => c.validation !== null).sort((a, b) => a.complexity - b.complexity || a.validation - b.validation);
  const front = [];
  let best = Infinity;
  for (const c of pts) if (c.validation < best) { front.push(c); best = c.validation; }
  return front;
}

function drawTrialCharts(container, d) {
  for (const box of container.querySelectorAll("[data-chart]")) {
    const [kind, target] = box.dataset.chart.split(/:(.*)/s);
    if (kind === "trace") {
      const tr = d.trace[target];
      const series = [{ name: "best", color: cssVar("--series-1"), points: tr.points.map(p => ({ x: p.step, y: p.best, segment: p.segment })) }];
      if (tr.points.some(p => p.median !== null && p.median !== undefined))
        series.push({ name: "median", color: cssVar("--series-2"), points: tr.points.map(p => ({ x: p.step, y: p.median, segment: p.segment })) });
      if (!tr.points.length) { box.appendChild(h("p", { class: "text-sm text-ink-2" }, "No search trace recorded by this engine.")); continue; }
      lineChart(box, { series, xLabel: "generation / step", yLabel: "train objective", logY: state.logY });
    } else if (kind === "pareto") {
      const cands = d.candidates.filter(c => c.target === target && c.validation !== null);
      const front = frontier(cands);
      const onFront = new Set(front);
      scatterChart(box, { points: cands.map(c => ({ x: c.complexity, y: c.validation, label: c.infix, highlight: c.selected, onFront: onFront.has(c) })),
        frontier: front.map(c => ({ x: c.complexity, y: c.validation })), xLabel: "complexity", yLabel: "validation objective",
        logY: state.logY && cands.every(c => c.validation > 0) });
    }
  }
}

function candidateTable(cands) {
  const top = [...cands].sort((a, b) => (b.selected - a.selected) || ((a.validation ?? Infinity) - (b.validation ?? Infinity))).slice(0, 15);
  return h("div", { class: "mt-3 overflow-x-auto" }, h("table", { class: "w-full text-xs" },
    h("thead", {}, h("tr", {}, ["", "Equation", "Complexity", "Train", "Validation", "Origin"].map(x => h("th", { class: "th" }, x)))),
    h("tbody", {}, top.map(c => h("tr", { class: c.selected ? "bg-accent-wash" : "" },
      h("td", { class: "td" }, c.selected ? "✓" : ""),
      h("td", { class: "td max-w-sm truncate font-mono", title: c.infix }, c.infix),
      h("td", { class: "td tabular-nums" }, fmt(c.complexity)),
      h("td", { class: "td tabular-nums" }, fmt(c.train)),
      h("td", { class: "td tabular-nums" }, fmt(c.validation)),
      h("td", { class: "td text-ink-2" }, c.origin || ""))))),
    cands.length > 15 ? h("p", { class: "mt-1 text-xs text-ink-2" }, `Showing 15 of ${cands.length} candidates.`) : null);
}

function metricsTable(records) {
  const rows = records.filter(m => m.value !== null && m.value !== undefined);
  const order = { test: 0, validation: 1, train: 2 };
  rows.sort((a, b) => (order[a.split] ?? 3) - (order[b.split] ?? 3) || a.metric.localeCompare(b.metric));
  return h("div", { class: "max-h-80 overflow-auto" }, h("table", { class: "w-full text-xs" },
    h("thead", {}, h("tr", {}, ["Split", "Target", "Metric", "Scope", "Value"].map(x => h("th", { class: "th sticky top-0 bg-surface" }, x)))),
    h("tbody", {}, rows.map(m => h("tr", {},
      h("td", { class: "td" }, m.split), h("td", { class: "td font-mono" }, m.target),
      h("td", { class: "td" }, m.metric), h("td", { class: "td text-ink-2" }, m.scope),
      h("td", { class: "td tabular-nums" }, fmt(m.value, 4)))))));
}

// ------------------------------------------------------------------ drawer
async function openDrawer(trialId) {
  const changed = state.drawer !== trialId;
  state.drawer = trialId;
  $("#drawer-title").textContent = trialId;
  const t = state.trials.find(x => x.trial_id === trialId);
  $("#drawer-status").replaceChildren(t ? pill(t.status) : "");
  $("#drawer").classList.remove("translate-x-full");
  $("#drawer").setAttribute("aria-hidden", "false");
  $("#drawer-backdrop").classList.remove("hidden");
  const body = $("#drawer-body");
  if (changed) body.replaceChildren(h("p", { class: "text-sm text-ink-2" }, "Loading…"));
  body.style.opacity = changed ? "1" : "0.6";
  await loadTrialInto(body, trialId);
  body.style.opacity = "1";
}

function closeDrawer(updateHash = true) {
  state.drawer = null;
  $("#drawer").classList.add("translate-x-full");
  $("#drawer").setAttribute("aria-hidden", "true");
  $("#drawer-backdrop").classList.add("hidden");
  if (updateHash && state.runId) setHash(state.runId, state.tab);
}

// ------------------------------------------------------------------ documentation
const docs = { nav: null, available: true, page: null, query: "" };

async function loadDocsNav() {
  if (docs.nav) return;
  try {
    const r = await api("/api/manual");
    docs.nav = r.nav; docs.available = r.available;
  } catch (e) { docs.nav = []; docs.available = false; }
}

function renderDocsNav() {
  const nav = $("#docs-nav");
  if (docs.query) return;
  const item = n => n.children
    ? h("div", { class: "mt-4" },
        h("div", { class: "px-2 pb-1 text-[11px] font-medium uppercase tracking-wide text-ink-2" }, n.title),
        n.children.map(item))
    : h("a", { href: `#/docs/${n.path}`, class: `doc-nav-item ${n.path === docs.page ? "doc-nav-active" : ""}` }, n.title);
  nav.replaceChildren(...(docs.nav || []).map(item));
  nav.querySelector(".doc-nav-active")?.scrollIntoView({ block: "nearest" });
}

async function showDoc(path, anchor) {
  await loadDocsNav();
  const body = $("#doc-body");
  if (!docs.available) {
    body.replaceChildren(h("h1", {}, "Documentation not installed"),
      h("p", {}, "This installation does not include the documentation pages."));
    return;
  }
  if (docs.page !== path) {
    let page;
    try { page = await api(`/api/manual/page/${path.split("/").map(encodeURIComponent).join("/")}`); }
    catch (e) {
      body.replaceChildren(h("h1", {}, "Page not found"), h("p", {}, path));
      docs.page = path; renderDocsNav(); return;
    }
    docs.page = path;
    $("#doc-section").textContent = page.section || "";
    body.innerHTML = page.html;              // packaged documentation (trusted, server-rendered)
    for (const pre of body.querySelectorAll("pre")) {
      const btn = h("button", { class: "doc-copy", type: "button" }, "Copy");
      btn.addEventListener("click", () => {
        navigator.clipboard?.writeText(pre.innerText.replace(/\nCopy$/, ""));
        btn.textContent = "Copied"; setTimeout(() => { btn.textContent = "Copy"; }, 1200);
      });
      pre.appendChild(btn);
    }
    $("#doc-toc").replaceChildren(...page.toc.map(t => h("a", {
      href: `#/docs/${path}::${t.id}`, class: `doc-toc-item ${t.level === 3 ? "pl-3" : ""}` }, t.title)));
    $("#doc-pager").replaceChildren(
      page.prev ? h("a", { href: `#/docs/${page.prev.path}`, class: "doc-pager" },
        h("span", { class: "text-xs text-ink-2" }, "Previous"), h("span", { class: "font-medium" }, `← ${page.prev.title}`)) : h("span"),
      page.next ? h("a", { href: `#/docs/${page.next.path}`, class: "doc-pager text-right" },
        h("span", { class: "text-xs text-ink-2" }, "Next"), h("span", { class: "font-medium" }, `${page.next.title} →`)) : h("span"));
    document.title = `${page.title} · srdiscovery docs`;
  }
  renderDocsNav();
  const target = anchor ? document.getElementById(anchor) : null;
  if (target) target.scrollIntoView({ block: "start" });
  else if (!anchor) $("#docs-main").scrollTop = 0;
}

let _sq = null;
function searchDocs(q) {
  docs.query = q.trim();
  clearTimeout(_sq);
  if (!docs.query) { renderDocsNav(); return; }
  _sq = setTimeout(async () => {
    const hits = await api(`/api/manual/search?q=${encodeURIComponent(docs.query)}`);
    if (q.trim() !== docs.query) return;
    const nav = $("#docs-nav");
    nav.replaceChildren(
      h("div", { class: "px-2 pb-2 text-xs text-ink-2" }, hits.length ? `${hits.length} result${hits.length > 1 ? "s" : ""}` : "No results"),
      ...hits.map(hit => h("a", { href: `#/docs/${hit.path}${hit.anchor ? `::${hit.anchor}` : ""}`, class: "doc-hit" },
        hit.section ? h("div", { class: "text-[11px] uppercase tracking-wide text-ink-2" }, hit.section) : null,
        h("div", { class: "font-medium" }, hit.title, hit.heading ? h("span", { class: "font-normal text-ink-2" }, ` › ${hit.heading}`) : null),
        h("div", { class: "mt-0.5 text-xs text-ink-2" }, hit.snippet))));
  }, 180);
}

// ------------------------------------------------------------------ live updates
let refreshing = false, pending = false;
async function refresh() {
  if (refreshing) { pending = true; return; }
  refreshing = true;
  try {
    document.body.classList.add("refreshing");
    await loadRuns();
    if (state.mode === "docs") return;
    if (state.runId) {
      await loadRun();
      renderRun();
      if (state.drawer) await openDrawer(state.drawer);
    } else await route();
  } finally {
    document.body.classList.remove("refreshing");
    refreshing = false;
    if (pending) { pending = false; refresh(); }
  }
}

function connectLive() {
  const dot = $("#live-dot"), text = $("#live-text");
  const es = new EventSource("/api/stream");
  es.onopen = () => { dot.className = "h-2 w-2 rounded-full bg-good"; text.textContent = "Live"; };
  es.addEventListener("change", () => refresh());
  es.onerror = () => { dot.className = "h-2 w-2 rounded-full bg-warning"; text.textContent = "Reconnecting"; };
}

// ------------------------------------------------------------------ boot
async function boot() {
  state.info = await api("/api/info");
  $("#logdir").textContent = state.info.logdir;
  $("#logdir").title = state.info.logdir;
  $("#run-filter").addEventListener("input", e => { state.runFilter = e.target.value; renderRunList(); });
  document.querySelectorAll("[data-tab]").forEach(b => b.addEventListener("click", () => setHash(state.runId, b.dataset.tab)));
  $("#drawer-close").addEventListener("click", () => closeDrawer());
  $("#drawer-backdrop").addEventListener("click", () => closeDrawer());
  document.addEventListener("keydown", e => { if (e.key === "Escape" && state.drawer) closeDrawer(); });
  $("#theme").addEventListener("click", () => {
    const dark = document.documentElement.classList.toggle("dark");
    try { localStorage.setItem("srd-theme", dark ? "dark" : "light"); } catch (e) { /* storage unavailable */ }
    renderRun();
    if (state.drawer) openDrawer(state.drawer);
  });
  let rz = null;
  window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { renderRun(); if (state.drawer) openDrawer(state.drawer); }, 200); });
  window.addEventListener("hashchange", route);
  $("#docs-search").addEventListener("input", e => searchDocs(e.target.value));
  $("#doc-body").addEventListener("click", e => {
    const a = e.target.closest("a");
    const href = a?.getAttribute("href") || "";
    if (href.startsWith("#") && !href.startsWith("#/")) {
      e.preventDefault();
      document.getElementById(href.slice(1))?.scrollIntoView({ block: "start" });
    }
  });
  await loadRuns();
  await route();
  connectLive();
}

boot();
