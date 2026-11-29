"""The example plugin package passes the public contract checks and plugs into
studies via the registry (runtime registration stands in for an installed entry point)."""

import sys
from pathlib import Path

import pytest

PLUGIN_SRC = Path(__file__).resolve().parents[2] / "examples/plugins/srdiscovery-example-plugin/src"


@pytest.fixture(scope="module")
def plugin():
    sys.path.insert(0, str(PLUGIN_SRC))
    import srd_example_plugin

    from srdiscovery.plugins import registry

    for name, target, group in (
            ("random_sampling", "srd_example_plugin:RandomSamplingSearch", "srdiscovery.engines"),
            ("pca_latent", "srd_example_plugin:PCAReconstructor", "srdiscovery.reconstructors")):
        registry.register(name, target, group, replace=True)
    yield srd_example_plugin
    registry._targets["srdiscovery.engines"].pop("random_sampling", None)
    registry._targets["srdiscovery.reconstructors"].pop("pca_latent", None)
    sys.path.remove(str(PLUGIN_SRC))


def test_engine_passes_contract(plugin):
    from srdiscovery.testing import check_engine_contract

    check_engine_contract(plugin.RandomSamplingSearch())


def test_reconstructor_passes_contract(plugin):
    from srdiscovery.data import make_split
    from srdiscovery.systems import load_problem
    from srdiscovery.testing import check_reconstructor_contract

    g = load_problem("ode/damped_pendulum").generate(seed=0, n_trajectories=6, n_points=40)
    sp = make_split(g.observations, policy="grouped", seed=0)
    check_reconstructor_contract(plugin.PCAReconstructor, g.observations,
                                 sp.mask(g.observations, "train"),
                                 features=["theta", "omega"], n_components=1)


def test_plugin_engine_runs_in_a_study(plugin, tmp_path):
    from srdiscovery.experiments import run_study

    man = run_study({"schema_version": 1, "study_id": "plug", "seeds": [1],
                     "matrix": {"problem": ["algebraic/hooke"],
                                "engine": ["native_gp", "random_sampling"]},
                     "budget": {"max_generations": 3, "population_size": 30}},
                    output_dir=tmp_path / "r")
    assert man.counts == {"completed": 2}


def test_plugin_reconstructor_runs_in_ried(plugin):
    from srdiscovery.data import make_split
    from srdiscovery.data.masks import MaskSpec
    from srdiscovery.expressions import Grammar
    from srdiscovery.search import SearchBudget
    from srdiscovery.systems import load_problem
    from srdiscovery.workflows.direct import SearchSettings
    from srdiscovery.workflows.partial_observability import run_partial_observability

    p = load_problem("ode/damped_pendulum")
    g = p.generate(seed=0, n_trajectories=6, n_points=40)
    sp = make_split(g.observations, policy="grouped", seed=0)
    r = run_partial_observability(g.observations, sp, target="alpha", mask=MaskSpec("L", ("L",)),
                 reconstruction="pca_latent",
                 reconstruction_options={"features": ["theta", "omega"]},
                 settings=SearchSettings(grammar=Grammar.from_dict(p.grammar),
                                         budget=SearchBudget(max_generations=2,
                                                             population_size=20)))
    assert r.details["reconstruction"]["latents"] == ["pca0"]
