"""Diffusion enrichment: frame contract, sampler, corrector, checkpoints (audit gap 9)."""

import numpy as np
import pytest

from srdiscovery.data.fields import fields_2d
from srdiscovery.enrichment import (
    EnrichmentPipeline,
    FrameRetention,
    PhysicsResidualCorrector,
    edm_sigmas,
    enrich,
    laplacian_2d,
)
from srdiscovery.systems.generators import generate


@pytest.fixture(scope="module")
def batch():
    g = generate("heat_2d", seed=0, n_runs=6, n=8, nt=17)
    return g, fields_2d(g.observations, ["u"])


@pytest.fixture(scope="module")
def pipe(batch):
    g, b = batch
    return EnrichmentPipeline.fit(b.subset([0, 1, 2, 3]), dx=g.metadata["dx"], steps=60,
                                  n_triples=500, seed=0, n_sampler_steps=6)


@pytest.mark.parametrize("n", [2, 4, 8, 16])
def test_frame_selection_seed_deterministic(batch, n):
    _, b = batch
    a = FrameRetention(n, seed=3).apply(b)
    c = FrameRetention(n, seed=3).apply(b)
    np.testing.assert_array_equal(a.observed, c.observed)
    assert (a.observed.sum(1) == n).all() and a.observed[:, 0].all() and a.observed[:, -1].all()


@pytest.mark.parametrize("arm", ["interpolation", "generative", "generative_physics"])
@pytest.mark.parametrize("n", [2, 4, 8, 16])
def test_retained_frames_bit_identical_and_origin_masks(batch, pipe, arm, n):
    _, b = batch
    exp = b.subset([4, 5])
    sparse = FrameRetention(n, seed=1).apply(exp)
    out, _ = enrich(pipe, sparse, arm, seed=0)
    ob = sparse.observed
    np.testing.assert_array_equal(out.observed, ob)  # synthetic = exactly ~observed
    assert np.array_equal(out.data[:, 0][ob], exp.data[:, 0][ob])
    assert np.isfinite(out.data).all()


def test_edm_schedule_endpoints():
    s = edm_sigmas(10)
    assert s[0] == pytest.approx(10.0) and s[-2] == pytest.approx(0.02) and s[-1] == 0.0
    assert np.all(np.diff(s) < 0)


def test_checkpoints_reload_to_identical_samples(batch, pipe, tmp_path):
    _, b = batch
    sparse = FrameRetention(4, seed=1).apply(b.subset([4]))
    paths = pipe.save(tmp_path)
    assert set(paths) == {"encoder", "denoiser", "pipeline", "corrector"}
    again = EnrichmentPipeline.load(tmp_path)
    a, _ = enrich(pipe, sparse, "generative", seed=5)
    c, _ = enrich(again, sparse, "generative", seed=5)
    np.testing.assert_array_equal(a.data, c.data)


def test_corrector_reduces_heat_residual(batch):
    g, b = batch
    seq, t = b.data[4, 0].copy(), np.asarray(b.times)
    ob = np.zeros(len(t), bool)
    ob[[0, 8, 16]] = True
    noisy = seq.copy()
    noisy[~ob] += np.random.default_rng(0).normal(0, 0.05, noisy[~ob].shape)

    def resid(s):
        r = (s[2:] - s[:-2]) / (t[2:] - t[:-2])[:, None, None] - 0.1 * laplacian_2d(
            s[1:-1], g.metadata["dx"])
        return float(np.mean(r ** 2))

    fixed = PhysicsResidualCorrector(g.metadata["dx"], kappa=0.1, steps=80).correct(noisy, t, ob)
    assert resid(fixed) < 0.5 * resid(noisy)
    np.testing.assert_array_equal(fixed[ob], noisy[ob])
