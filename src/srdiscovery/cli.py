"""Command line interface: ``srdiscovery <command>``."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

from ._version import __version__

EXIT_OK, EXIT_ERROR, EXIT_INVALID, EXIT_UNAVAILABLE = 0, 1, 2, 3


def _csv_list(s: str | None) -> list[str] | None:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def _grammar_args(args) -> dict:
    g: dict = {}
    if args.operators:
        g["operators"] = {o: 1.0 for o in _csv_list(args.operators)}
    if args.max_depth:
        g["max_depth"] = args.max_depth
    if args.max_size:
        g["max_size"] = args.max_size
    return g


def _budget_args(args) -> dict:
    return {"max_generations": args.generations, "population_size": args.population,
            "max_seconds": args.max_seconds}


def _print_metrics(metrics: list[dict], splits=("test",)) -> None:
    for m in metrics:
        if m["split"] in splits:
            v = m["value"]
            vs = "n/a" if v is None else f"{v:.6g}"
            print(f"  [{m['scope']}/{m['split']}] {m['target']} {m['metric']} = {vs}"
                  + (f"  ({m['unavailable_reason']})" if m.get("unavailable_reason") else ""))


@contextlib.contextmanager
def _live(out: Path):
    """Log progress events to ``<out>/events.jsonl`` (read live by ``srdiscovery board``)."""
    from . import progress

    with progress.log_to(out / "events.jsonl", run="fit"):
        progress.emit("stage", stage="search")
        try:
            yield
        except BaseException as exc:
            progress.emit("status", status="failed", reason=f"{type(exc).__name__}: {exc}")
            raise
        progress.emit("status", status="completed", reason=None)


def cmd_fit(args) -> int:
    from .api import fit_observations
    from .data.schema import ObservationSet
    from .experiments.report import generate_report

    obs = ObservationSet.from_csv(args.data, target=args.target, inputs=_csv_list(args.inputs),
                                  group=args.group_column)
    fractions = {"train": 1 - args.validation_fraction - args.test_fraction,
                 "validation": args.validation_fraction, "test": args.test_fraction}
    out = Path(args.output)
    with _live(out):
        res = fit_observations(
            obs, target=args.target, split_policy=args.split_policy, fractions=fractions,
            engine=args.engine, grammar=_grammar_args(args) or None, seed=args.seed,
            budget=_budget_args(args), reference=args.reference)
    res.save(out, command=" ".join(sys.argv), data_path=str(args.data))
    report = generate_report(out, out / "report")
    print(f"selected: {res.best_equation}")
    _print_metrics(res.metrics)
    print(f"artifacts: {out}  report: {report}")
    return EXIT_OK


def cmd_fit_dynamics(args) -> int:
    from .api import fit_dynamics
    from .data.schema import ObservationSet
    from .experiments.report import generate_report

    states = _csv_list(args.states)
    obs = ObservationSet.from_csv(args.data, inputs=[], states=states, group=args.group_column,
                                  time=args.time)
    fractions = {"train": 1 - args.validation_fraction - args.test_fraction,
                 "validation": args.validation_fraction, "test": args.test_fraction}
    ref = json.loads(args.reference) if args.reference else None
    out = Path(args.output)
    with _live(out):
        res = fit_dynamics(obs, states=states, fractions=fractions, engine=args.engine,
                           grammar=_grammar_args(args) or None, seed=args.seed,
                           budget=_budget_args(args), calibration=args.calibration,
                           reference=ref)
    res.save(out, command=" ".join(sys.argv), data_path=str(args.data))
    report = generate_report(out, out / "report")
    print(f"selected system: {res.best_equation}")
    _print_metrics(res.metrics)
    print(f"artifacts: {out}  report: {report}")
    return EXIT_OK


def cmd_evaluate(args) -> int:
    import pyarrow.csv as pacsv

    from .api import load_fit
    from .experiments.store import write_json

    res = load_fit(args.run)
    eq = res.best_equation
    table = pacsv.read_csv(args.data)
    X = {v: table.column(v).to_numpy() for v in eq.variables}
    y = table.column(eq.target).to_numpy()
    metrics = res.evaluate(X, y, reference=args.reference, split=args.split_name)
    out = Path(args.output) if args.output else Path(args.run) / f"evaluation_{Path(args.data).stem}.json"
    write_json(out, {"run": str(args.run), "data": str(args.data), "equation": str(eq),
                     "metrics": metrics})
    print(f"equation: {eq}")
    _print_metrics(metrics, splits=(args.split_name,))
    print(f"wrote {out}")
    return EXIT_OK


def cmd_generate(args) -> int:
    import pyarrow.csv as pacsv

    from .systems.catalog import load_problem

    p = load_problem(args.problem)
    gen = p.generate(seed=args.seed, noise=args.noise)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pacsv.write_csv(gen.observations.to_arrow(), args.output)
    print(f"wrote {args.output} ({len(gen.observations)} rows) from {p.problem_id}")
    return EXIT_OK


def cmd_study(args) -> int:
    from .experiments.planner import plan_study
    from .experiments.runner import resume_study, run_study
    from .experiments.spec import StudyValidationError, load_study

    try:
        if args.study_cmd == "resume":
            m = resume_study(args.run, retry_failed=args.retry_failed, force=args.force,
                             max_trials=args.max_trials, verbose=True,
                             jobs=getattr(args, "jobs", 1))
            print(f"status: {m.status}  counts: {m.counts}")
            return EXIT_OK
        spec = load_study(args.spec, profile=getattr(args, "profile", None))
        plan = plan_study(spec)
    except StudyValidationError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_INVALID
    if args.study_cmd == "validate":
        print(f"valid: {spec.study_id} (profile {spec.profile}) -> {len(plan.trials)} trials, "
              f"{len(plan.data_conditions)} shared data conditions; {plan.counts()}")
        return EXIT_OK
    if args.study_cmd == "plan":
        for t in plan.trials:
            print(f"{t.trial_id}  {t.planned_status:<11} seed={t.seed} {t.condition} "
                  f"data={t.data_condition_id}" + (f"  ({t.reason})" if t.reason else ""))
        return EXIT_OK
    m = run_study(spec, output_dir=args.output, max_trials=args.max_trials, verbose=True,
                  jobs=args.jobs)
    print(f"status: {m.status}  counts: {m.counts}  run: {args.output}")
    return EXIT_OK


def cmd_board(args) -> int:
    try:
        from .board.app import serve
    except ImportError as exc:  # pragma: no cover - depends on the extra
        print(f"error: the board needs the 'board' extra (pip install "
              f"'sr-ecosystem[board]'): {exc}", file=sys.stderr)
        return EXIT_ERROR
    if not Path(args.logdir).is_dir():
        print(f"error: log directory {args.logdir!r} does not exist", file=sys.stderr)
        return EXIT_ERROR
    serve(args.logdir, host=args.host, port=args.port, poll_seconds=args.poll,
          open_browser=args.open)
    return EXIT_OK


def cmd_report(args) -> int:
    from .experiments.report import generate_report

    path = generate_report(args.run, args.output)
    print(f"report: {path}")
    return EXIT_OK


def cmd_review(args) -> int:
    from . import review

    if args.action == "list":
        print(review.list_run(args.run, top=args.top))
    elif args.action == "decide":
        if (args.accept is None) == (args.reject is None):
            print("error: give exactly one of --accept RANK or --reject RANK")
            return EXIT_INVALID
        rank = args.accept if args.accept is not None else args.reject
        rec = review.decide(args.run, trial_id=args.trial, rank=rank,
                            decision="accept" if args.accept is not None else "reject",
                            note=args.note or "")
        print(f"recorded {rec['decision']} of {rec['target']} = {rec['expression']}")
    else:
        priors = dict(kv.split("=", 1) for kv in (args.unit or []))
        st = review.revise(args.run, args.output, unit_priors=priors or None,
                           prior_mode=args.prior_mode, note=args.note or "")
        print(f"wrote {args.output} (study {st['study_id']}, "
              f"{len(st['revision']['decisions'])} decisions)")
    return EXIT_OK


def cmd_fetch(args) -> int:
    from .datasets import fetch

    st = fetch(args.manifest, args.dest, offline=args.offline)
    for src in st["sources"]:
        print(f"{src['id']}: {src['state']}" + (f" ({src['reason']})" if src.get("reason") else ""))
    s = st["summary"]
    if s["checksum_mismatch"]:
        return EXIT_ERROR
    return EXIT_UNAVAILABLE if s["missing_input"] else EXIT_OK


def cmd_compare(args) -> int:
    from .evaluation.statistics import compare_arms
    from .experiments.store import read_parquet, write_json

    rows = read_parquet(Path(args.run) / "metrics.parquet")
    res = compare_arms(rows, axis=args.axis, a=args.a, b=args.b, metric=args.metric,
                       scope=args.scope, split=args.split, test=args.test, target=args.target)
    out = Path(args.output) if args.output else Path(args.run) / "report" / (
        f"compare_{args.axis}_{args.a}_vs_{args.b}_{args.metric}.json")
    write_json(out, res)
    p = res["p_value"]
    print(f"{args.test}: {args.a} - {args.b} on {args.metric} ({res['n_pairs']} pairs): "
          f"mean diff {res['mean_difference']}, p = {p}"
          + (f" ({res['unavailable_reason']})" if res.get("unavailable_reason") else ""))
    print(f"wrote {out}")
    return EXIT_OK


def cmd_engines(args) -> int:
    from .plugins import registry

    for name in registry.names():
        info = registry.info(name)
        print(f"{name:<12} {'available' if info.available else 'unavailable'}"
              + (f"  ({info.reason})" if info.reason else ""))
    return EXIT_OK


def _add_search_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--engine", default="native_gp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True, help="output directory for artifacts")
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--population", type=int, default=200)
    p.add_argument("--max-seconds", type=float, default=None,
                   help="wall-time cap (makes results machine-dependent)")
    p.add_argument("--operators", help="comma-separated operator IDs, e.g. add,sub,mul,pdiv")
    p.add_argument("--max-depth", type=int)
    p.add_argument("--max-size", type=int)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--test-fraction", type=float, default=0.2)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="srdiscovery",
        description="Scientific symbolic regression: direct fits, discovery studies, reports.")
    ap.add_argument("--version", action="version", version=f"srdiscovery {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fit", help="direct SR on a CSV (train/validation/test split)")
    p.add_argument("data")
    p.add_argument("--target", required=True)
    p.add_argument("--inputs", help="comma-separated input columns (default: numeric non-ID columns)")
    p.add_argument("--split-policy", choices=["random_rows", "grouped", "temporal"], default=None)
    p.add_argument("--group-column", default=None)
    p.add_argument("--reference", help="known law used ONLY for evaluation, e.g. '-(k*x)'")
    _add_search_args(p)
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("fit-dynamics", help="recover an ODE system from trajectories in a CSV")
    p.add_argument("data")
    p.add_argument("--states", required=True)
    p.add_argument("--time", required=True)
    p.add_argument("--group-column", required=True, help="trajectory ID column")
    p.add_argument("--calibration", choices=["none", "rollout"], default="none")
    p.add_argument("--reference", help='JSON map used only for evaluation, e.g. \'{"v": "-4*x"}\'')
    _add_search_args(p)
    p.set_defaults(func=cmd_fit_dynamics)

    p = sub.add_parser("evaluate", help="score a saved equation on held-out CSV data")
    p.add_argument("run")
    p.add_argument("--data", required=True)
    p.add_argument("--reference")
    p.add_argument("--split-name", default="heldout")
    p.add_argument("--output")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("generate", help="write a benchmark problem's data to CSV")
    p.add_argument("problem")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("study", help="validate, plan, run or resume a study")
    ssub = p.add_subparsers(dest="study_cmd", required=True)
    for name in ("validate", "plan", "run"):
        q = ssub.add_parser(name)
        q.add_argument("spec")
        q.add_argument("--profile", help="study profile name (e.g. smoke, reference, full)")
        if name == "run":
            q.add_argument("--output", required=True)
            q.add_argument("--max-trials", type=int, default=None,
                           help="stop after N executed trials (leaves the run resumable)")
            q.add_argument("--jobs", type=int, default=1,
                           help="run trials in N worker processes")
    q = ssub.add_parser("resume")
    q.add_argument("--jobs", type=int, default=1)
    q.add_argument("run")
    q.add_argument("--retry-failed", action="store_true")
    q.add_argument("--force", action="store_true", help="accept changed code/dependency fingerprints")
    q.add_argument("--max-trials", type=int, default=None)
    p.set_defaults(func=cmd_study)

    p = sub.add_parser("report", help="regenerate a report from saved artifacts (no search)")
    p.add_argument("run")
    p.add_argument("--output")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("review", help="accept/reject candidates and write a revised study")
    p.add_argument("action", choices=["list", "decide", "revise"])
    p.add_argument("run")
    p.add_argument("--trial")
    p.add_argument("--accept", type=int)
    p.add_argument("--reject", type=int)
    p.add_argument("--note")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--unit", action="append", help="declared unit prior VAR=UNITS (repeatable)")
    p.add_argument("--prior-mode", choices=["hard", "soft"], default="hard")
    p.add_argument("--output", help="revised study YAML (revise)")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("fetch", help="fetch and SHA-256-verify the datasets of a manifest")
    p.add_argument("manifest", help="a data_manifest.yaml or a directory containing one")
    p.add_argument("--dest", default="data")
    p.add_argument("--offline", action="store_true")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("compare", help="paired comparison of two arms from a study run")
    p.add_argument("run")
    p.add_argument("--axis", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--metric", default="nmse")
    p.add_argument("--scope", default="observed_label")
    p.add_argument("--split", default="test")
    p.add_argument("--target")
    p.add_argument("--test", choices=["paired_t", "wilcoxon"], default="paired_t")
    p.add_argument("--output")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("engines", help="list search engines and their availability")
    p.set_defaults(func=cmd_engines)
    p = sub.add_parser("board", help="web dashboard for the runs below a directory "
                                     "(needs the 'board' extra)")
    p.add_argument("--logdir", default="runs", help="directory holding runs (default: runs)")
    p.add_argument("--host", default="127.0.0.1",
                   help="bind address (default 127.0.0.1; use 0.0.0.0 to share on a network)")
    p.add_argument("--port", type=int, default=6006)
    p.add_argument("--poll", type=float, default=2.0, help="seconds between change checks")
    p.add_argument("--open", action="store_true", help="open a browser tab")
    p.set_defaults(func=cmd_board)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
