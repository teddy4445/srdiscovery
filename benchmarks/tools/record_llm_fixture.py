"""Record the offline LLM replay fixture used by the llm_guided_sr smoke recipe.

Runs the recipe's LLM arm with the deterministic HeuristicProvider stand-in
(provider: heuristic) and saves every scored reply to the fixture path. The
replay run in CI then needs zero provider calls; any change to the search that
reaches an unrecorded expression fails loudly with a replay miss.

    uv run python tools/record_llm_fixture.py
    # real model (needs Hugging Face access and the torch/transformers stack):
    uv run python tools/record_llm_fixture.py --provider transformers \
        --model-id <hf-id> --revision <commit> --fixture benchmarks/tests/fixtures/<name>.jsonl

The first line of the fixture is a header with the numeric-stack fingerprint; replay
misses on a different stack name the mismatching versions.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "papers" / "llm_guided_sr" / "smoke.yaml"


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json

    from srdiscovery.experiments.runner import run_study
    from srdiscovery.experiments.spec import load_study
    from srdiscovery.knowledge.llm.cache import HEADER_KEY, stack_header

    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["heuristic", "transformers"], default="heuristic")
    ap.add_argument("--model-id")
    ap.add_argument("--revision")
    ap.add_argument("--fixture", help="output path (default: the recipe's fixture)")
    args = ap.parse_args(argv)
    recipe = yaml.safe_load(RECIPE.read_text())
    study = copy.deepcopy(recipe["study"])
    fixture = Path(args.fixture).resolve() if args.fixture else (
        RECIPE.parent / study["objectives"]["llm_replay"]["fixture"]).resolve()
    obj = study["objectives"]["llm_replay"]
    obj["provider"] = args.provider
    if args.provider == "heuristic":
        obj.setdefault("implausible", ["mass"])
    else:
        if not (args.model_id and args.revision):
            ap.error("--provider transformers needs --model-id and --revision")
        obj["model_id"], obj["model_revision"] = args.model_id, args.revision
    study["matrix"]["objective"] = ["llm_replay"]
    with tempfile.TemporaryDirectory() as tmp:
        spec = load_study(study, source_path=str(RECIPE))
        run_study(spec, output_dir=Path(tmp) / "run")
        cache = Path(tmp) / "run" / "llm_cache" / "llm_replay.jsonl"
        fixture.parent.mkdir(parents=True, exist_ok=True)
        lines = sorted(set(cache.read_text().splitlines()))
        header = json.dumps({HEADER_KEY: {**stack_header(), "provider": args.provider}},
                            sort_keys=True)
        fixture.write_text("\n".join([header] + lines) + "\n")
    print(f"recorded {len(lines)} replies -> {fixture}")


if __name__ == "__main__":
    main()
