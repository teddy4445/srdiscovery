"""Board: log-directory discovery, JSON API, live detection, path safety."""

import json
import time

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import srdiscovery  # noqa: E402
from srdiscovery.board.app import create_app  # noqa: E402
from srdiscovery.board.store import LogdirStore  # noqa: E402

STUDY = {"schema_version": 1, "study_id": "board-test", "seeds": [1],
         "matrix": {"problem": ["algebraic/hooke"], "noise": [0.0, 0.05], "engine": ["native_gp"]},
         "budget": {"max_generations": 3, "population_size": 30}}


@pytest.fixture(scope="module")
def logdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("logdir")
    srdiscovery.run_study(STUDY, output_dir=root / "studies" / "s1")
    from srdiscovery.cli import main

    assert main(["fit", "examples/data/hooke.csv", "--target", "force", "--generations", "3",
                 "--population", "30", "--output", str(root / "fit1")]) == 0
    return root


@pytest.fixture(scope="module")
def client(logdir):
    return TestClient(create_app(logdir))


def test_runs_are_discovered(client):
    runs = {r["id"]: r for r in client.get("/api/runs").json()}
    assert set(runs) == {"studies/s1", "fit1"}
    s = runs["studies/s1"]
    assert s["kind"] == "study" and s["status"] == "completed" and s["counts"] == {"completed": 2}
    assert runs["fit1"]["kind"] == "fit" and runs["fit1"]["status"] == "completed"


def test_study_detail_trials_and_trial(client):
    d = client.get("/api/runs/studies/s1").json()
    assert d["name"] == "board-test" and d["spec"]["study_id"] == "board-test"
    trials = client.get("/api/runs/studies/s1/trials").json()
    assert len(trials) == 2 and all(t["status"] == "completed" for t in trials)
    t = trials[0]
    assert t["equation"].startswith("force =") and t["latex"] and t["complexity"] > 0
    assert any(k.startswith("r2|test|") for k in t["metrics"])
    det = client.get(f"/api/runs/studies/s1/trials/{t['trial_id']}").json()
    assert det["candidates"] and sum(c["selected"] for c in det["candidates"]) >= 1
    assert det["trace"]["force"]["points"][0]["step"] == 0
    assert det["seeds"] and det["metric_records"]


def test_fit_run_as_single_trial(client):
    det = client.get("/api/runs/fit1/trials/fit").json()
    assert det["equation"] and det["trace"]
    assert client.get("/api/runs/fit1/trials/other").status_code == 404


def test_files_and_path_safety(client, logdir):
    assert client.get("/api/runs/fit1/files/report/report.md").status_code == 200
    assert client.get("/api/runs/fit1/files/../../etc/passwd").status_code == 404
    assert client.get("/api/runs/fit1/files/splits.parquet").status_code == 404   # not servable
    assert client.get("/api/runs/..").status_code == 404
    assert client.get("/api/runs/nope").status_code == 404


def test_index_and_static(client):
    r = client.get("/")
    assert r.status_code == 200 and "srdiscovery board" in r.text
    for f in ("app.js", "charts.js", "app.css"):
        assert client.get(f"/static/{f}").status_code == 200


def test_live_running_trial_detection(tmp_path):
    """A trial with an attempt but no COMPLETED.json is running (fresh) or interrupted."""
    srdiscovery.run_study(STUDY, output_dir=tmp_path / "s")
    tdir = next((tmp_path / "s" / "trials").iterdir())
    (tdir / "COMPLETED.json").unlink()
    adir = next(tdir.glob("attempt-*"))
    (adir / "stage.txt").write_text("search")
    with open(adir / "events.jsonl", "a") as fh:
        fh.write(json.dumps({"t": time.time(), "kind": "search_start", "target": "force",
                             "engine": "native_gp"}) + "\n")
        fh.write(json.dumps({"t": time.time(), "kind": "search", "target": "force",
                             "step": 0, "best": 0.5, "median": 1.0}) + "\n")
    store = LogdirStore(tmp_path)
    run = store.list_runs()[0]
    assert run["status"] == "running" and run["counts"]["running"] == 1
    live = store.live("s")
    assert live[0]["stage"] == "search" and live[0]["trace"]["force"]["points"][-1]["best"] == 0.5
    stale = LogdirStore(tmp_path, live_seconds=0.0)
    assert stale.list_runs()[0]["counts"].get("interrupted") == 1


def test_signature_changes_with_disk(tmp_path):
    store = LogdirStore(tmp_path)
    s0 = store.signature()
    (tmp_path / "f").mkdir()
    (tmp_path / "f" / "events.jsonl").write_text('{"kind":"stage","stage":"search"}\n')
    assert store.signature() != s0 and store.list_runs()[0]["kind"] == "fit"


# ------------------------------------------------------------------ documentation
def test_docs_navigation_matches_mkdocs(client):
    import yaml

    r = client.get("/api/manual").json()
    assert r["available"]
    cfg = yaml.safe_load(open("mkdocs.yml"))

    def paths(items):
        for it in items:
            for v in it.values():
                yield from (paths(v) if isinstance(v, list) else [v])

    def nav_paths(items):
        for it in items:
            yield from nav_paths(it["children"]) if "children" in it else [it["path"]]

    assert list(nav_paths(r["nav"])) == list(paths(cfg["nav"]))


def test_every_docs_page_renders(client):
    import yaml

    cfg = yaml.safe_load(open("mkdocs.yml"))

    def paths(items):
        for it in items:
            for v in it.values():
                yield from (paths(v) if isinstance(v, list) else [v])

    for p in paths(cfg["nav"]):
        page = client.get(f"/api/manual/page/{p}")
        assert page.status_code == 200, p
        body = page.json()["html"]
        # unrendered directives would appear as their own paragraphs
        assert body and "<p>::: " not in body and "<p>--8&lt;--" not in body, p
        assert "API reference unavailable" not in body, p


def test_docs_snippets_api_links_and_assets(client):
    ex = client.get("/api/manual/page/examples/distillation.md").json()
    assert "srdiscovery.distill" in ex["html"] and ex["prev"] and ex["next"]
    api = client.get("/api/manual/page/reference/discover.md").json()
    assert "fit_partial_observability" in api["html"] and "api-sig" in api["html"]
    assert any(t["title"] == "distill" for t in api["toc"])
    guide = client.get("/api/manual/page/tutorials/board.md").json()
    assert "/api/manual/assets/assets/board-overview.png" in guide["html"]
    assert client.get("/api/manual/assets/assets/board-overview.png").status_code == 200
    assert client.get("/api/manual/assets/../pyproject.toml").status_code == 404
    assert client.get("/api/manual/page/../README.md").status_code == 404
    assert client.get("/api/manual/page/nope.md").status_code == 404


def test_docs_search(client):
    hits = client.get("/api/manual/search", params={"q": "latent reconstruction"}).json()
    assert hits and all({"path", "title", "snippet"} <= set(h) for h in hits)
    assert any(h["path"].startswith(("tutorials/", "reference/")) for h in hits)
    assert client.get("/api/manual/search", params={"q": ""}).json() == []


def test_branding_credits_and_site_only_blocks(client):
    index = client.get("/").text
    assert "/static/favicon.svg" in index and "https://acml.teddylazebnik.com/" in index
    for name in ("favicon.svg", "acml-logo.svg", "acml-logo-white.svg"):
        assert client.get(f"/static/{name}").status_code == 200
    home = client.get("/api/manual/page/index.md").json()["html"]
    assert "<video" not in home and "site-only" not in home      # website-only intro video
    assert "/api/manual/assets/assets/how-it-works.png" in home
    credits = client.get("/api/manual/page/credits.md").json()
    assert "https://acml.teddylazebnik.com/" in credits["html"]
    assert client.get("/api/manual/assets/assets/acml-logo.svg").status_code == 200
