"""Reports regenerated purely from persisted run artifacts (no search, no data).

Output is deterministic for a given run directory (no generation timestamps),
so regenerating a report yields byte-identical files.
"""

from __future__ import annotations

import csv
import io
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from .artifacts import load_discovery
from .store import atomic_write_text, read_json, read_jsonl, read_parquet


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if v != v:
            return "n/a"
        return f"{v:.{digits}g}"
    return str(v)


def _md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _csv(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def _latex(header: list[str], rows: list[list], caption: str) -> str:
    esc = lambda s: str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")  # noqa: E731
    lines = ["\\begin{table}[ht]", "\\centering", f"\\caption{{{esc(caption)}}}",
             "\\begin{tabular}{" + "l" * len(header) + "}", "\\hline",
             " & ".join(esc(h) for h in header) + " \\\\", "\\hline"]
    lines += [" & ".join(esc(_fmt(c)) for c in r) + " \\\\" for r in rows]
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def _try_figure(path: Path, plot) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig = plt.figure(figsize=(5, 3.5))
    plot(fig.add_subplot(111))
    fig.tight_layout()
    fig.savefig(path, dpi=120, metadata={"Software": None, "Creation Time": None})
    plt.close(fig)
    return path.name


def _metric_rows(metrics: list[dict]) -> list[list]:
    order = {"observed_label": 0, "derivative_label": 1, "rollout": 2, "structure": 3,
             "structure_cost": 4, "cost": 5}
    rows = sorted(metrics, key=lambda m: (order.get(m["scope"], 9), m["split"], m["target"],
                                          m["metric"]))
    return [[m["scope"], m["split"], m["target"], m["metric"], m["value"],
             m.get("unavailable_reason") or ""] for m in rows if m["scope"] != "cost"]


def fit_report(run_dir: Path, out: Path) -> list[str]:
    art = load_discovery(run_dir)
    man, model = art["manifest"], art["model"]
    files = []
    mrows = _metric_rows(art["metrics"])
    header = ["scope", "split", "target", "metric", "value", "unavailable_reason"]
    atomic_write_text(out / "metrics.csv", _csv(header, mrows))
    atomic_write_text(out / "metrics.tex", _latex(header[:5], [r[:5] for r in mrows],
                                                  "Evidence for the selected equation"))
    cands = art["candidates"]
    crow = []
    for c in cands:
        v = c.get("validation") or {}
        crow.append([c["target"], c["rank"], "yes" if c["selected"] else "", c["complexity"],
                     (c["train"].get("terms") or {}).get("nmse"),
                     (v.get("terms") or {}).get("nmse") if v else None, c["infix"]])
    cheader = ["target", "rank", "selected", "complexity", "train_nmse", "validation_nmse",
               "equation"]
    atomic_write_text(out / "candidates.csv", _csv(cheader, crow))
    files += ["metrics.csv", "metrics.tex", "candidates.csv"]

    def pareto(ax):
        for tgt in sorted({c["target"] for c in cands}):
            pts = [(c["complexity"], (c.get("validation") or c["train"]).get("terms", {}).get("nmse"))
                   for c in cands if c["target"] == tgt]
            pts = [(x, y) for x, y in pts if y is not None and y > 0]
            if pts:
                ax.scatter(*zip(*pts), s=12, label=tgt)
        ax.set_xlabel("complexity")
        ax.set_ylabel("validation NMSE")
        ax.set_yscale("log")
        ax.legend(fontsize=7)

    fig = _try_figure(out / "pareto.png", pareto)
    if fig:
        files.append(fig)
    eq_lines = (
        [f"- `{s}`: d{s}/dt = `{e['infix']}`" for s, e in art["selected"]["equations"].items()]
        if art["selected"].get("kind") == "equation_system"
        else [f"- `{model}`"]
    )
    s = man["settings"]
    lines = [
        "# Discovery report",
        "",
        f"Workflow: **{man['workflow']}**, engine `{s['engine']}`, seed {s['seed']}, "
        f"package {man['environment']['package_version']} (code {man['environment']['code_fingerprint']}).",
        f"Dataset `{man['dataset'].get('dataset_id')}` version `{man['dataset'].get('version')}`, "
        f"{man['dataset'].get('n_rows')} rows, fingerprint `{man['data_fingerprint'][:16]}`.",
        f"Split: {art['details']['split']['policy']} over {art['details']['split']['unit']}s "
        f"(train {len(art['details']['split']['partitions'].get('train', []))}, validation "
        f"{len(art['details']['split']['partitions'].get('validation', []))}, test "
        f"{len(art['details']['split']['partitions'].get('test', []))}). Coefficients fitted on "
        "train, structure selected on validation, evidence computed on test.",
        "",
        "## Selected equation",
        "",
        *eq_lines,
        "",
        "```latex",
        art["selected"]["latex"],
        "```",
        "",
        "## Evidence (scopes are reported separately)",
        "",
        _md_table(header, mrows),
        "",
    ]
    roll = art["details"].get("rollout")
    if roll:
        lines += ["## Held-out rollouts (per trajectory)", ""]
        rr = []
        for part, recs in roll.items():
            for r in recs:
                rr.append([part, r["trajectory_id"], r["status"], r.get("nmse"), r.get("reason") or ""])
        lines += [_md_table(["split", "trajectory", "status", "nmse", "reason"], rr), ""]
    if "calibration" in art["details"]:
        lines += ["## Calibration", "", "```json",
                  __import__("json").dumps(art["details"]["calibration"], indent=2, sort_keys=True),
                  "```", ""]
    lines += ["## Candidate archive", "",
              _md_table(cheader, crow[:25]), "",
              "Search: " + ", ".join(
                  f"{t}: {v['termination_reason']} after {v['budget_used'].get('evaluations')} "
                  "evaluations" for t, v in art["search_summary"].items()) + ".",
              ""]
    if fig:
        lines += [f"![Pareto front]({fig})", ""]
    rs = art["details"].get("response_surface")
    if rs:
        fa, fb = rs["features"]

        def surface(ax):
            ga, gb = rs["grid"][fa], rs["grid"][fb]
            styles = {"teacher": "-", "student": "--", "direct_sr": ":"}
            for name, z in rs["surfaces"].items():
                cs = ax.contour(gb, ga, z, levels=6, linestyles=styles.get(name, "-."),
                                linewidths=1)
                cs.collections[0].set_label(name) if hasattr(cs, "collections") else None
            ax.set_xlabel(fb)
            ax.set_ylabel(fa)
            ax.set_title("response surfaces (solid teacher, dashed student, dotted direct SR)",
                         fontsize=7)

        sfig = _try_figure(out / "response_surface.png", surface)
        lines += ["## Response surfaces", "",
                  f"Features `{fa}` x `{fb}` (largest teacher permutation importance); other "
                  "inputs at training medians. NRMSE against the teacher surface: "
                  + ", ".join(f"{k} {v:.3g}" for k, v in rs["nrmse_vs_teacher"].items()) + ".",
                  ""]
        if sfig:
            files.append(sfig)
            lines += [f"![Response surfaces]({sfig})", ""]
    atomic_write_text(out / "report.md", "\n".join(lines))
    files.insert(0, "report.md")
    return files


def _group_key(row: dict, cond_cols: list[str]) -> tuple:
    return tuple(row.get(c) for c in cond_cols)


#: Preferred control arm per axis for automatic paired comparisons.
CONTROL_ARMS = {"objective": "default", "representation": "tabular", "enrichment": "real_only",
                "reconstruction": "none", "calibration": "none", "knowledge": "00000",
                "observation": "full"}
PRIMARY_METRICS = (("nmse", "observed_label"), ("nmse", "derivative_label"),
                   ("rollout_nmse", "rollout"), ("nmse", "residual_label"))


def primary_metric(metrics: list[dict]) -> tuple[str, str] | None:
    """The first (metric, scope) of PRIMARY_METRICS present on the test split."""
    have = {(m["metric"], m["scope"]) for m in metrics if m["split"] == "test"
            and m["value"] is not None and ":" not in str(m.get("target", ""))}
    return next((p for p in PRIMARY_METRICS if p in have), None)


def _holm(pvals: list[float | None]) -> list[float | None]:
    idx = sorted([i for i, p in enumerate(pvals) if p is not None], key=lambda i: pvals[i])
    out: list[float | None] = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (len(idx) - rank) * pvals[i]))
        out[i] = running
    return out


def uncertainty_and_tests(trials: list[dict], metrics: list[dict], cond_cols: list[str]):
    """Bootstrap CIs per condition (resampling seeds) and paired tests per axis."""
    from ..evaluation.statistics import (
        grouped_bootstrap_ci,
        pair_records,
        paired_t_test,
        wilcoxon_signed_rank,
    )

    pm = primary_metric(metrics)
    if pm is None:
        return None, [], []
    metric, scope = pm
    prim = [m for m in metrics if m["metric"] == metric and m["scope"] == scope
            and m["split"] == "test" and ":" not in str(m.get("target", ""))]
    # one value per trial (max over targets: a system is as good as its worst equation)
    per_trial: dict[str, dict] = {}
    for m in prim:
        r = per_trial.setdefault(m["trial_id"], {**{c: m.get(c) for c in cond_cols},
                                                 "seed": m["seed"], "value": -np.inf})
        if m["value"] is not None:
            r["value"] = max(r["value"], float(m["value"]))
    status = {t["trial_id"]: t for t in trials}
    groups: dict[tuple, list] = defaultdict(list)
    for t in trials:
        v = per_trial.get(t["trial_id"], {}).get("value")
        groups[_group_key(t, cond_cols)].append(
            (t["seed"], v if v is not None and np.isfinite(v) else np.nan))
    ci_rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        vals = [v for _, v in groups[key]]
        ci = grouped_bootstrap_ci(vals, [str(sd) for sd, _ in groups[key]],
                                  statistic=np.median, n_resamples=1000, seed=0)
        ci_rows.append([*key, len(vals), int(np.isfinite(vals).sum()), ci["estimate"], ci["low"],
                        ci["high"]])
    cost = defaultdict(dict)
    for m in metrics:
        if m["scope"] == "cost" and m["metric"] in ("search_evaluations", "runtime_seconds") \
                and m["value"] is not None and ":" not in str(m.get("target", "")):
            cost[m["trial_id"]][m["metric"]] = float(m["value"])
    records = [{**{c: status[tid].get(c) for c in cond_cols}, "seed": r["seed"], "metric": metric,
                "scope": scope, "split": "test", "target": "primary",
                "value": r["value"] if np.isfinite(r["value"]) else None,
                "evals": cost[tid].get("search_evaluations"),
                "runtime": cost[tid].get("runtime_seconds")}
               for tid, r in per_trial.items()]
    recovered = defaultdict(list)
    for m in metrics:
        if m["metric"] == "structure_recovered" and ":" not in str(m.get("target", "")):
            recovered[m["trial_id"]].append(m["value"] == 1.0)

    def rate(col, arm):
        ts = [t for t in trials if str(t.get(col)) == arm and t["status"] != "unavailable"]
        if not ts or not any(recovered.get(t["trial_id"]) for t in ts):
            return None
        hits = sum(bool(recovered.get(t["trial_id"])) and all(recovered[t["trial_id"]])
                   for t in ts)
        return f"{hits}/{len(ts)}"
    test_rows = []
    for col in cond_cols:
        axis = col.removeprefix("cond_")
        arms = sorted({str(t.get(col)) for t in trials if t.get(col) is not None})
        if len(arms) < 2 or axis in ("problem", "noise"):
            continue
        ctrl = CONTROL_ARMS.get(axis) if CONTROL_ARMS.get(axis) in arms else arms[0]
        for arm in arms:
            if arm == ctrl:
                continue
            recs = [{**r, col: str(r[col])} for r in records]
            xa, xb, keys = pair_records(recs, axis=axis, a=arm, b=ctrl, metric=metric,
                                        scope=scope, split="test")
            ea, eb, _ = pair_records([{**r, "value": r["evals"]} for r in recs], axis=axis,
                                     a=arm, b=ctrl, metric=metric, scope=scope, split="test")
            fa, fb = np.asarray(ea, float), np.asarray(eb, float)
            ok = np.isfinite(fa) & np.isfinite(fb) & (fb > 0)
            ratio = float(np.median(fa[ok]) / np.median(fb[ok])) if ok.any() else None
            ra, rb, _ = pair_records([{**r, "value": r["runtime"]} for r in recs], axis=axis,
                                     a=arm, b=ctrl, metric=metric, scope=scope, split="test")
            fa, fb = np.asarray(ra, float), np.asarray(rb, float)
            ok = np.isfinite(fa) & np.isfinite(fb) & (fb > 0)
            rt_ratio = float(np.median(fa[ok] / fb[ok])) if ok.any() else None
            t = paired_t_test(xa, xb)
            w = wilcoxon_signed_rank(xa, xb)
            test_rows.append([axis, arm, ctrl, t.n_pairs, t.mean_difference, t.p_value,
                              w.p_value, ratio, None, rate(col, arm), rate(col, ctrl), rt_ratio,
                              t.unavailable_reason or ""])
    holm = _holm([r[5] for r in test_rows])
    for r, h in zip(test_rows, holm):
        r[8] = h
    return pm, ci_rows, test_rows


def modal_outcomes(trials: list[dict], cond_cols: list[str]) -> list[list]:
    """Most repeated selected structure (constants masked) per condition, across seeds:
    the most repeated outcome across seeds."""
    from collections import Counter

    from ..expressions import parse
    from ..workflows.feature_groups import structure_key

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for t in trials:
        groups[_group_key(t, cond_cols)].append(t)
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        done = [t for t in groups[key] if t["status"] == "completed" and t.get("equation")]
        if len(groups[key]) < 2 or not done:
            continue
        keys, example = [], {}
        for t in done:
            eq = t["equation"]
            rhs = eq.split("=", 1)[1] if "=" in eq else eq
            try:
                k = structure_key(parse(rhs.strip()))
            except Exception:
                k = rhs.strip()
            keys.append(k)
            example.setdefault(k, eq)
        k, n = Counter(keys).most_common(1)[0]
        rows.append([*key, len(done), k, f"{n}/{len(groups[key])}", example[k]])
    return rows


#: Numeric axes that can span a landscape (heat-map) grid.
LANDSCAPE_AXES = ("noise", "train_fraction", "retained_frames")
#: Physical-consistency and latent-geometry metrics summarised per condition.
DIAGNOSTIC_METRICS = (("symmetry_violation", "physical_consistency"),
                      ("bc_ic_residual", "physical_consistency"),
                      ("compactness_raw", "latent_geometry"),
                      ("compactness_latent", "latent_geometry"),
                      ("silhouette_raw", "latent_geometry"),
                      ("silhouette_latent", "latent_geometry"))


def _trial_value(ms: list[dict], metric: str, scope: str) -> float | None:
    for m in ms:
        if (m["metric"] == metric and m["scope"] == scope and m["split"] == "test"
                and m["value"] is not None and ":" not in str(m.get("target", ""))):
            return m["value"]
    return None


def landscapes(trials: list[dict], by_trial: dict, cond_cols: list[str]):
    """Median test primary metric over seeds on a grid of two numeric axes (the first two
    of LANDSCAPE_AXES with at least two values), one grid per combination of the other
    condition values. Failed trials contribute no value (cells show ``n ok/planned``)."""
    axes = [f"cond_{a}" for a in LANDSCAPE_AXES
            if len({t.get(f"cond_{a}") for t in trials} - {None}) >= 2]
    if len(axes) < 2:
        return None, []
    ax1, ax2 = axes[:2]
    others = [c for c in cond_cols if c not in (ax1, ax2)]
    cells: dict = defaultdict(list)
    planned: dict = defaultdict(int)
    for t in trials:
        k = (tuple(t.get(c) for c in others), t.get(ax1), t.get(ax2))
        planned[k] += 1
        if t["status"] != "completed":
            continue
        ms = by_trial.get(t["trial_id"], [])
        v = next((x for x in (_trial_value(ms, m, sc) for m, sc in PRIMARY_METRICS)
                  if x is not None), None)
        if v is not None:
            cells[k].append(v)
    v1 = sorted({k[1] for k in planned})
    v2 = sorted({k[2] for k in planned})
    header = [c.removeprefix("cond_") for c in others] + [
        f"{ax1.removeprefix('cond_')} \\ {ax2.removeprefix('cond_')}"] + [str(v) for v in v2]
    rows = []
    for o in sorted({k[0] for k in planned}, key=lambda x: tuple(str(i) for i in x)):
        for a in v1:
            row = [*o, a]
            for b in v2:
                vals = cells.get((o, a, b), [])
                row.append(statistics.median(vals) if vals else None)
            rows.append(row)
    return (ax1.removeprefix("cond_"), ax2.removeprefix("cond_")), [header, *rows]


def diagnostics(trials: list[dict], by_trial: dict, cond_cols: list[str]) -> list[list]:
    """Median physical-consistency and latent-geometry metrics per
    condition; empty when no trial reports them."""
    groups: dict = defaultdict(list)
    for t in trials:
        if t["status"] == "completed":
            groups[_group_key(t, cond_cols)].append(by_trial.get(t["trial_id"], []))
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        vals = []
        for m, sc in DIAGNOSTIC_METRICS:
            xs = [v for v in (_trial_value(ms, m, sc) for ms in groups[key]) if v is not None]
            vals.append(statistics.median(xs) if xs else None)
        if any(v is not None for v in vals):
            rows.append([*key, *vals])
    return rows


def study_report(run_dir: Path, out: Path) -> list[str]:
    man = read_json(run_dir / "manifest.json")
    trials = read_parquet(run_dir / "trials.parquet")
    metrics = read_parquet(run_dir / "metrics.parquet") if (run_dir / "metrics.parquet").is_file() else []
    cond_cols = sorted({k for t in trials for k in t if k.startswith("cond_")})
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for t in trials:
        groups[_group_key(t, cond_cols)].append(t)
    by_trial: dict[str, list[dict]] = defaultdict(list)
    for m in metrics:
        by_trial[m["trial_id"]].append(m)

    def get(tid, metric, scope, split="test", agg=None):
        vals = [m["value"] for m in by_trial.get(tid, []) if m["metric"] == metric
                and m["scope"] == scope and m["split"] == split and m["value"] is not None
                and ":" not in str(m.get("target", ""))]
        if not vals:
            return None
        return agg(vals) if agg else vals[0]

    header = [c.removeprefix("cond_") for c in cond_cols] + [
        "planned", "completed", "failed/timed out", "unavailable", "recovered (all targets)",
        "median test label nmse", "median test derivative nmse", "median test rollout nmse",
        "rollout failures"]
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        ts = groups[key]
        n = len(ts)
        done = [t for t in ts if t["status"] == "completed"]
        recovered = 0
        lab, der, rol, rf = [], [], [], 0
        for t in done:
            rec = [m["value"] for m in by_trial[t["trial_id"]] if m["metric"] == "structure_recovered"
                   and ":" not in str(m.get("target", ""))]
            if rec and all(v == 1.0 for v in rec):
                recovered += 1
            v = get(t["trial_id"], "nmse", "observed_label")
            if v is not None:
                lab.append(v)
            v = get(t["trial_id"], "nmse", "derivative_label", agg=max)
            if v is not None:
                der.append(v)
            v = get(t["trial_id"], "rollout_nmse", "rollout")
            if v is not None:
                rol.append(v)
            rf += int(get(t["trial_id"], "rollout_failures", "rollout") or 0)
        med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
        avail = n - sum(t["status"] == "unavailable" for t in ts)
        rows.append([*key, n, len(done), sum(t["status"] in ("failed", "timed_out") for t in ts),
                     n - avail, f"{recovered}/{avail}", med(lab), med(der), med(rol), rf])
    atomic_write_text(out / "summary.csv", _csv(header, rows))
    atomic_write_text(out / "summary.tex", _latex(header, rows, f"Study {man['study_id']}"))
    theader = ["trial_id", *[c.removeprefix("cond_") for c in cond_cols], "seed", "status",
               "attempt", "equation", "reason"]
    trows = [[t["trial_id"], *[t.get(c) for c in cond_cols], t["seed"], t["status"],
              t.get("attempt"), t.get("equation"), t.get("reason") or ""]
             for t in sorted(trials, key=lambda r: r["index"])]
    atomic_write_text(out / "trials.csv", _csv(theader, trows))
    files = ["report.md", "summary.csv", "summary.tex", "trials.csv"]

    def recov(ax):
        labels = [" / ".join(str(x) for x in r[: len(cond_cols)]) for r in rows]
        fr = [int(r[len(cond_cols) + 4].split("/")[0]) / max(1, int(r[len(cond_cols) + 4].split("/")[1]))
              for r in rows]
        ax.barh(range(len(rows)), fr)
        ax.set_yticks(range(len(rows)), labels, fontsize=6)
        ax.set_xlim(0, 1)
        ax.set_xlabel("structure recovery rate (failures count as not recovered)")

    fig = _try_figure(out / "recovery.png", recov)
    if fig:
        files.append(fig)
    pm, ci_rows, test_rows = uncertainty_and_tests(trials, metrics, cond_cols)
    ci_header = [c.removeprefix("cond_") for c in cond_cols] + [
        "trials", "with value", "median", "ci95 low", "ci95 high"]
    t_header = ["axis", "arm", "control", "pairs", "mean diff (arm - control)", "paired t p",
                "wilcoxon p", "eval budget ratio", "holm p (t)", "recovered (arm)",
                "recovered (control)", "runtime ratio", "note"]
    modal = modal_outcomes(trials, cond_cols)
    m_header = [c.removeprefix("cond_") for c in cond_cols] + [
        "completed", "most repeated structure", "share", "example equation"]
    if modal:
        atomic_write_text(out / "modal_outcomes.csv", _csv(m_header, modal))
        files.append("modal_outcomes.csv")
    if pm:
        atomic_write_text(out / "uncertainty.csv", _csv(ci_header, ci_rows))
        atomic_write_text(out / "paired_tests.csv", _csv(t_header, test_rows))
        files += ["uncertainty.csv", "paired_tests.csv"]
    land_axes, land = landscapes(trials, by_trial, cond_cols)
    if land:
        atomic_write_text(out / "landscape.csv", _csv(land[0], land[1:]))
        files.append("landscape.csv")
    diag = diagnostics(trials, by_trial, cond_cols)
    d_header = [c.removeprefix("cond_") for c in cond_cols] + [m for m, _ in DIAGNOSTIC_METRICS]
    if diag:
        atomic_write_text(out / "diagnostics.csv", _csv(d_header, diag))
        files.append("diagnostics.csv")
    counts = man.get("trial_counts", {})
    lines = [
        f"# Study report: {man['study_id']}",
        "",
        f"Profile `{man['profile']}`, run status **{man['status']}**, created {man['created']}, "
        f"package {man['environment']['package_version']} (code {man['fingerprints']['code']}).",
        "Trial counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + ".",
        "Failed and unavailable trials stay in the denominators below.",
        "",
        "## Summary by condition",
        "",
        _md_table(header, rows),
        "",
        "Label error, derivative fit, rollout accuracy and structural recovery are separate "
        "evidence fields; derivative labels are finite-difference estimates. Columns summarise "
        "the primary model of each trial; paired controls inside a trial (targets such as "
        "`y:direct_sr`, `y:teacher`) are in metrics.parquet and the per-trial reports.",
        "",
    ]
    if pm:
        lines += [
            f"## Uncertainty: test `{pm[0]}` ({pm[1]})", "",
            "Median over seeds with a 95% percentile bootstrap interval (seeds resampled; "
            "failed trials are counted in `trials` but have no value).", "",
            _md_table(ci_header, ci_rows), "",
            "## Paired comparisons", "",
            "Each arm against the axis control, paired on all other condition values and the "
            "seed. Holm correction across the comparisons below. `eval budget ratio` is the "
            "median ratio of search evaluations (arm / control): comparisons far from 1 are "
            "not budget-matched.", "",
            _md_table(t_header, test_rows) if test_rows else "_No varying axis with paired "
            "arms._", "",
            "`recovered` counts trials whose selected equation recovered the reference "
            "structure (failures count as not recovered); `runtime ratio` is the median "
            "paired ratio of trial runtimes (arm / control).", ""]
    if land:
        lines += [f"## Landscape: {land_axes[0]} x {land_axes[1]}", "",
                  "Median test primary metric (first available of label NMSE, derivative "
                  "NMSE, rollout NMSE) over completed seeds; rows are "
                  f"`{land_axes[0]}`, columns `{land_axes[1]}`.", "",
                  _md_table(land[0], land[1:]), ""]
    if diag:
        lines += ["## Physical consistency and latent geometry", "",
                  "Medians over completed seeds on test: declared-symmetry violation and "
                  "normalised boundary/initial residual (0 = consistent), neighbourhood "
                  "compactness (mean kNN distance, standardised) and silhouette, in the raw "
                  "feature space and the frozen encoder's latent space.", "",
                  _md_table(d_header, diag), ""]
    if modal:
        lines += ["## Most repeated outcome across seeds", "",
                  "Selected structures with constants masked; the share is over all planned "
                  "seeds of the condition.", "", _md_table(m_header, modal), ""]
    lines += [
        "## Trials",
        "",
        _md_table(theader, trows),
        "",
    ]
    if fig:
        lines += [f"![Recovery]({fig})", ""]
    atomic_write_text(out / "report.md", "\n".join(lines))
    from . import html_report as H

    ncc = len(cond_cols)
    labels = [" / ".join(str(x) for x in r[:ncc]) for r in rows]
    fracs = [int(r[ncc + 4].split("/")[0]) / max(1, int(r[ncc + 4].split("/")[1])) for r in rows]
    sections = [("Summary by condition", H.table("summary", header, rows)),
                ("Structure recovery", H.recovery_svg(labels, fracs))]
    if pm:
        sections += [(f"Uncertainty: test {pm[0]} ({pm[1]})", H.table("ci", ci_header, ci_rows)),
                     ("Paired comparisons", '<p class="note">Arm vs axis control, paired on '
                      "all other conditions and seed; Holm-corrected; eval budget ratio far "
                      "from 1 means not budget-matched.</p>"
                      + H.table("tests", t_header, test_rows))]
    if land:
        sections.append((f"Landscape: {land_axes[0]} x {land_axes[1]}",
                         H.table("landscape", land[0], land[1:])))
    if diag:
        sections.append(("Physical consistency and latent geometry",
                         H.table("diagnostics", d_header, diag)))
    if modal:
        sections.append(("Most repeated outcome across seeds", H.table("modal", m_header, modal)))
    sections.append(("Trials", H.table("trials", theader, trows,
                                       status_col=theader.index("status"))))
    meta = (f"Profile <code>{man['profile']}</code> · status <b>{man['status']}</b> · "
            f"package {man['environment']['package_version']} · code "
            f"{man['fingerprints']['code']} · " + ", ".join(
                f"{k}={v}" for k, v in sorted(counts.items())))
    atomic_write_text(out / "report.html", H.render(
        title=f"Study report: {man['study_id']}", meta=meta, sections=sections,
        data={"summary": [dict(zip(header, r)) for r in rows],
              "trials": [dict(zip(theader, r)) for r in trows]}))
    files.append("report.html")
    return files


def generate_report(run_dir: str | Path, output_dir: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    out = Path(output_dir) if output_dir else run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    if (run_dir / "manifest.json").is_file():
        study_report(run_dir, out)
    elif (run_dir / "fit_manifest.json").is_file():
        fit_report(run_dir, out)
    else:
        raise FileNotFoundError(f"{run_dir} has neither manifest.json nor fit_manifest.json")
    return out / "report.md"


__all__ = ["generate_report", "read_jsonl"]
