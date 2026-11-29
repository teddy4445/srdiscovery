"""PhysLDM tracks: generators, track physics, trained corrector, workflow."""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.data.fields import fields_2d
from srdiscovery.enrichment import EnrichmentPipeline
from srdiscovery.enrichment.tracks import _Spectral, get_track, soft_argmin
from srdiscovery.expressions import Grammar, evaluate
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.systems.generators import generate
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.generative_enrichment import run_generative_enrichment_track


def _rows(track, gen, **kw):
    g = generate(gen, seed=0, n_runs=2, **kw)
    tr = get_track(track)
    b = fields_2d(g.observations, list(tr.channels))
    F = {c: b.data[0, i] for i, c in enumerate(tr.channels)}
    o = g.observations
    scal = {s: float(o.columns[s][0]) for s in tr.scalars}
    rows = tr.rows(F, b.times, np.ones(len(b.times), bool), scal, g.metadata["dx"], "all")
    return g, tr, F, b, scal, rows


def test_navier_stokes_rows_satisfy_v_momentum():
    g, tr, F, b, scal, rows = _rows("navier_stokes", "navier_stokes_2d", n=24, nt=8)
    ref = g.reference["v_t"]
    errs = [np.mean((evaluate(ref, r) - r["v_t"]) ** 2) / np.var(r["v_t"]) for _, r in rows]
    assert max(errs) < 1e-3
    S = _Spectral(24, g.metadata["dx"])
    div = S.d(F["u"][0], -2) + S.d(F["v"][0], -1)
    assert np.abs(div).max() < 1e-10


def test_heat_fourier_rows_follow_fouriers_law():
    g, tr, F, b, scal, rows = _rows("heat_fourier", "heat_fourier_2d", n=16, nt=6)
    _, r = rows[2]
    pred = evaluate(g.reference["qx"], r)
    assert np.corrcoef(pred.ravel(), r["qx"].ravel())[0, 1] > 0.98


def test_gravity_rows_recover_softened_distance_with_estimated_source():
    g, tr, F, b, scal, rows = _rows("gravity_potential", "moving_mass_potential", n=32)
    _, r = rows[0]
    pred = evaluate(g.reference["r_soft"], r)
    assert np.median(np.abs(pred - r["r_soft"]) / r["r_soft"]) < 0.05
    xm, ym = soft_argmin(F["phi"][0])
    assert abs(xm - F["xm"][0, 0, 0]) < 1.0 and abs(ym - F["ym"][0, 0, 0]) < 1.0
    assert "xm" not in r and "ym" not in r  # evaluation-only channels never become inputs


def test_navier_stokes_projection_removes_divergence():
    tr = get_track("navier_stokes")
    rng = np.random.default_rng(0)
    F = {c: rng.normal(size=(3, 16, 16)) for c in ("u", "v", "p")}
    ob = np.array([True, False, True])
    dx = 2 * np.pi / 16
    out = tr.project(F, np.arange(3.0), ob, {"nu": 0.01}, dx)
    S = _Spectral(16, dx)
    assert np.abs(S.d(out["u"][1], -2) + S.d(out["v"][1], -1)).max() < 1e-10
    assert np.array_equal(out["u"][0], F["u"][0])  # measured frames untouched
    d = tr.diagnostics(out, np.arange(3.0), ob, {"nu": 0.01}, dx)
    assert d["divergence_relative"] < 1e-10


def test_multichannel_pipeline_trained_corrector_and_checkpoint(tmp_path):
    g = generate("heat_fourier_2d", seed=0, n_runs=8, n=12, nt=8)
    lib = fields_2d(g.observations, ["T", "qx", "qy"])
    pipe = EnrichmentPipeline.fit(lib, dx=1.0, channels=(0, 1, 2), n_components=6, steps=80,
                                  hidden=32, n_triples=400, trained_corrector={},
                                  anchor="interpolation")
    cm = pipe.corrector_model
    assert cm["n_pairs"] > 0 and cm["train_mse_after"] <= cm["train_mse_before"]
    seq = np.moveaxis(lib.data[0], 0, 1)
    ob = np.zeros(8, bool)
    ob[[0, 3, 7]] = True
    out = pipe.generate(seq, ob, seed=1, corrected=True)
    assert out.shape == seq.shape and np.array_equal(out[ob], seq[ob])
    pipe.save(tmp_path)
    again = EnrichmentPipeline.load(tmp_path)
    assert again.channels == (0, 1, 2) and again.anchor == "interpolation"
    assert np.allclose(again.generate(seq, ob, seed=1, corrected=True), out)
    with pytest.raises(ValueError):
        EnrichmentPipeline.fit(lib, dx=1.0, channels=(0,), steps=5, anchor="spline")


@pytest.mark.parametrize("problem,arm", [("diffusion/navier_stokes", "generative_physics"),
                                         ("diffusion/gravity_potential", "generative_physics"),
                                         ("diffusion/heat_fourier", "real_only")])
def test_track_workflow_end_to_end(problem, arm):
    p = load_problem(problem)
    g = p.generate(seed=0, n_runs=12, n=16, nt=8)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=0)
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=3, population_size=30), seed=1)
    r = run_generative_enrichment_track(g.observations, sp, track=g.metadata["track"],
                            dx=g.metadata["dx"], n_frames=3, arm=arm, settings=st,
                            pipeline_options={"steps": 60, "n_components": 6, "hidden": 32,
                                              "n_triples": 300},
                            reference=g.reference[p.target], reference_source="gt",
                            max_rows_per_part=300)
    names = {(m.metric, m.split) for m in r.metrics}
    assert any(s == "reference" for _, s in names)  # ground-truth validity metrics
    if arm != "real_only":
        assert ("measured_frames_preserved", "validation") in names
        assert any(m.metric == "measured_frames_preserved" and m.value == 1.0
                   for m in r.metrics)
        assert "trained_corrector" in r.details
    with pytest.raises(ValueError):
        get_track("magnetohydrodynamics")
