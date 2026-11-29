"""Live progress events (read by the board)."""

import json

import numpy as np

import srdiscovery
from srdiscovery import progress


def test_no_sink_no_file(tmp_path):
    progress.emit("search", step=1)            # silently ignored
    assert not progress.active()
    assert list(tmp_path.iterdir()) == []


def test_fit_logs_generations(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (80, 2))
    path = tmp_path / "events.jsonl"
    with progress.log_to(path, run="t"):
        assert progress.active()
        srdiscovery.fit(X, X[:, 0] * 2, budget={"max_generations": 4, "population_size": 40})
    events, offset = progress.read_events(path)
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "search_start" and "search" in kinds
    steps = [e["step"] for e in events if e["kind"] == "search"]
    assert steps == sorted(steps) and steps[0] == 0
    assert all(e["run"] == "t" and "t" in e for e in events)
    assert offset == len(events)


def test_read_events_offset_and_torn_line(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text(json.dumps({"kind": "a"}) + "\n" + json.dumps({"kind": "b"}) + "\n{\"kind\": ")
    ev, off = progress.read_events(p)
    assert [e["kind"] for e in ev] == ["a", "b"] and off == 2
    ev2, off2 = progress.read_events(p, since=1)
    assert [e["kind"] for e in ev2] == ["b"] and off2 == 2


def test_nonfinite_values_become_null(tmp_path):
    p = tmp_path / "e.jsonl"
    with progress.log_to(p):
        progress.emit("search", best=float("inf"), arr=[np.float64(1.5), float("nan")])
    ev, _ = progress.read_events(p)
    assert ev[0]["best"] is None and ev[0]["arr"] == [1.5, None]
