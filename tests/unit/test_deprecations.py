"""Renamed features keep their old names as warned aliases for one release."""

import warnings

import pytest

from srdiscovery._deprecations import ALIASES, normalize_study, resolve
from srdiscovery.experiments.spec import load_study
from srdiscovery.plugins import registry
from srdiscovery.workflows.feature_groups import FeatureGroupSearchConfig


def test_resolve_warns_and_maps():
    with pytest.warns(FutureWarning, match="use 'feature_group_search'"):
        assert resolve("workflow", "scimed") == "feature_group_search"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve("workflow", "graph") == "graph"     # current names are silent


def test_every_alias_targets_a_new_name():
    for kind, table in ALIASES.items():
        assert not set(table) & set(table.values()), kind


def test_study_normalisation_rewrites_old_names():
    raw = {"workflow": "ried", "matrix": {"engine": ["symbolic_pinn"], "enrichment": ["ldm"]},
           "workflow_options": {"scimed": {"loss": "scimed_robust",
                                           "gate_rule": "reference_code"},
                                "graph": {"encoder_options": {"architecture": "paper"}}},
           "profiles": {"reference": {"workflow_options": {
               "ried": {"latent_selection": {"delta_variant": "section_3.5"}}}}}}
    with pytest.warns(FutureWarning):
        d = normalize_study(raw)
    assert d["workflow"] == "partial_observability"
    assert d["matrix"] == {"engine": ["pinn_sr"], "enrichment": ["generative"]}
    fg = d["workflow_options"]["feature_group_search"]
    assert fg == {"loss": "mixed_norm", "gate_rule": "t_test_or_consensus"}
    assert d["workflow_options"]["graph"]["encoder_options"]["architecture"] == "gcn"
    lat = d["profiles"]["reference"]["workflow_options"]["partial_observability"]
    assert lat["latent_selection"]["delta_variant"] == "loose"
    assert raw["workflow"] == "ried"                    # input is not mutated


def test_old_study_still_loads():
    study = {"schema_version": 1, "study_id": "old-names", "seeds": [0],
             "workflow": "scimed", "matrix": {"problem": ["algebraic/hooke"]},
             "workflow_options": {"scimed": {"loss": "scimed_reference"}}}
    with pytest.warns(FutureWarning):
        spec = load_study(study)
    assert spec.workflow == "feature_group_search"
    assert spec.workflow_options["feature_group_search"]["loss"] == "mse_mae_max"


def test_python_level_aliases():
    with pytest.warns(FutureWarning):
        cfg = FeatureGroupSearchConfig(loss="scimed_reference", gate_rule="reference_code")
    assert (cfg.loss, cfg.gate_rule) == ("mse_mae_max", "t_test_or_consensus")
    with pytest.warns(FutureWarning):
        assert registry.info("symbolic_pinn").name == "pinn_sr"
