"""LLM-guided SR smoke recipe replays offline with the original prompt."""

import subprocess
import sys

from srdiscovery.experiments import load_study, run_study
from srdiscovery.experiments.store import read_json

TINY = {"max_generations": 4, "population_size": 40}


def test_llm_objective_arm_replays_offline(tmp_path, repo):
    fixture = repo / "benchmarks/tests/fixtures/ball_drop_original_prompt_replay.jsonl"
    import yaml

    recipe = yaml.safe_load((repo / "benchmarks/papers/llm_guided_sr/smoke.yaml").read_text())
    study = recipe["study"]
    study["objectives"]["llm_replay"]["fixture"] = str(fixture)
    spec = load_study(study)
    m = run_study(spec, output_dir=tmp_path / "run")
    assert m.status == "completed"
    llm = next(t for t in m.trials if t["cond_objective"] == "llm_replay")
    d = read_json(tmp_path / "run" / llm["path"] / "details.json")["objective"]
    assert d["stats"]["model_calls"] == 0 and d["stats"]["replay_misses"] == 0
    assert d["stats"]["cache_hits"] > 0 and d["answer_disclosed"] is False
    cands = (tmp_path / "run" / llm["path"] / "candidates.jsonl").read_text()
    assert '"coupling_mode": "in_search"' in cands
    base = next(t for t in m.trials if t["cond_objective"] == "default")
    assert base["data_condition_id"] == llm["data_condition_id"]
    out = subprocess.run([sys.executable, "-m", "srdiscovery", "compare", str(tmp_path / "run"),
                          "--axis", "objective", "--a", "llm_replay", "--b", "default",
                          "--metric", "nmse", "--target", "v"],
                         capture_output=True, text=True, check=True)
    assert "1 pairs" in out.stdout
