"""``srbench`` command line: reproduce paper recipes and check smoke golden values."""

from __future__ import annotations

import argparse
import sys

from . import PAPERS, ROOT

GOLDEN = ROOT.parent / "tests" / "golden" / "smoke_metrics.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="srbench", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reproduce", help="run a paper recipe (benchmarks/papers/<recipe>)")
    p.add_argument("paper", help="recipe directory or recipe name")
    p.add_argument("--profile", choices=["smoke", "reference", "paper"], default="smoke")
    p.add_argument("--output", required=True)
    p = sub.add_parser("verify-smoke", help="run smoke recipes and compare with golden values")
    p.add_argument("--papers", default=str(PAPERS))
    p.add_argument("--golden", default=str(GOLDEN))
    p.add_argument("--output", default="runs/verify-smoke")
    p.add_argument("--recipe", action="append")
    p.add_argument("--update", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--reuse", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "reproduce":
        from pathlib import Path

        from .reproduce import reproduce

        paper = Path(a.paper)
        if not paper.is_dir() and (PAPERS / a.paper).is_dir():
            paper = PAPERS / a.paper
        return reproduce(paper, profile=a.profile, output=a.output)
    from .verify import verify_smoke

    mm, stack = verify_smoke(papers_dir=a.papers, golden_path=a.golden, output_dir=a.output,
                             recipes=a.recipe or None, update=a.update, strict=a.strict,
                             reuse=a.reuse)
    if a.update:
        return 0
    for m in mm:
        print(f"MISMATCH {m}")
    if mm:
        print(f"{len(mm)} mismatch(es); golden values were recorded on {stack}")
        return 1
    print("all smoke recipes match their golden values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
