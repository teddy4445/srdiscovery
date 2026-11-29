import pytest

from srdiscovery.data import ObservationSet, SplitPlan, StandardScaler, make_split
from srdiscovery.systems import load_problem


def sho(seed=1):
    return load_problem("ode/simple_harmonic_oscillator").generate(seed=seed).observations


def test_random_split_disjoint_and_covering():
    obs = load_problem("algebraic/hooke").generate(seed=0).observations
    sp = make_split(obs, seed=5)
    assert sp.policy == "random_rows" and sp.unit == "sample"
    sp.check_covers(obs)
    sizes = {p: len(sp.ids(p)) for p in ("train", "validation", "test")}
    assert sizes == {"train": 120, "validation": 40, "test": 40}
    assert make_split(obs, seed=5) == sp  # deterministic


def test_grouped_split_has_no_trajectory_leakage():
    obs = sho()
    sp = make_split(obs, seed=3)
    assert sp.policy == "grouped" and sp.unit == "group"
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        ga = set(obs.group_ids[sp.mask(obs, a)])
        gb = set(obs.group_ids[sp.mask(obs, b)])
        assert not ga & gb
    # every row of a trajectory lands in the same partition
    for gid in set(obs.group_ids):
        parts = {p for p in ("train", "validation", "test") if gid in sp.ids(p)}
        assert len(parts) == 1


def test_overlapping_partitions_rejected():
    with pytest.raises(ValueError):
        SplitPlan("random_rows", "sample", {"train": ("a", "b"), "test": ("b",)})


def test_scaler_fits_on_train_only_and_refuses_test():
    obs = load_problem("algebraic/hooke").generate(seed=0).observations
    sp = make_split(obs, seed=1)
    sc = StandardScaler(["k"]).fit(obs, sp, partitions=("train",))
    assert sc.mean_["k"] == pytest.approx(obs.columns["k"][sp.mask(obs, "train")].mean())
    assert sc.fitted_on["n_rows"] == 120
    with pytest.raises(ValueError):
        StandardScaler(["k"]).fit(obs, sp, partitions=("train", "test"))
    out = sc.transform(obs)
    assert out.lineage.origin("k") == "derived"


def test_csv_roles_and_ids(tmp_path, repo):
    obs = ObservationSet.from_csv(repo / "examples/data/hooke.csv", target="force")
    assert obs.ids_with_role("input") == ["k", "x", "mass"]
    assert obs.sample_ids[0] == "s0000"
    traj = ObservationSet.from_csv(repo / "examples/data/sho.csv", inputs=[], states=["x", "v"],
                                   group="group_id", time="t")
    assert traj.layout == "trajectory" and len(traj.trajectories()) == 20


def test_fingerprint_changes_with_data():
    a, b = sho(1), sho(2)
    assert a.fingerprint() != b.fingerprint()
    assert a.fingerprint() == sho(1).fingerprint()
