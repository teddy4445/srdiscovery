"""Split plans with explicit partitions over stable IDs.

A ``SplitPlan`` partitions *units* (samples for tabular data, groups for
trajectories/events) into ``train``, ``validation`` (used for selection) and
``test`` (outer test, reserved for evaluation). Membership is generated
before any learned preprocessing is fitted.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .schema import ObservationSet

PARTITIONS = ("train", "validation", "test")
POLICIES = ("random_rows", "grouped", "temporal")


@dataclass(frozen=True)
class SplitPlan:
    policy: str
    unit: str  # "sample" or "group"
    partitions: dict[str, tuple[str, ...]]
    seed: int | None = None
    fractions: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"unknown split policy {self.policy!r}")
        if self.unit not in ("sample", "group"):
            raise ValueError("unit must be 'sample' or 'group'")
        seen: set[str] = set()
        for name, ids in self.partitions.items():
            if name not in PARTITIONS:
                raise ValueError(f"unknown partition {name!r}")
            overlap = seen.intersection(ids)
            if overlap:
                raise ValueError(f"units in more than one partition: {sorted(overlap)[:5]}")
            seen.update(ids)

    def ids(self, partition: str) -> tuple[str, ...]:
        return self.partitions.get(partition, ())

    def unit_ids(self, obs: ObservationSet) -> np.ndarray:
        if self.unit == "group":
            if obs.group_ids is None:
                raise ValueError("grouped split requires group IDs")
            return obs.group_ids
        return obs.sample_ids

    def mask(self, obs: ObservationSet, *partitions: str) -> np.ndarray:
        wanted: set[str] = set()
        for p in partitions:
            wanted.update(self.ids(p))
        return np.isin(self.unit_ids(obs), list(wanted))

    def view(self, obs: ObservationSet, *partitions: str) -> ObservationSet:
        return obs.subset(self.mask(obs, *partitions))

    def check_covers(self, obs: ObservationSet) -> None:
        units = set(self.unit_ids(obs).tolist())
        assigned = set().union(*[set(v) for v in self.partitions.values()])
        if "train_fraction_of_train" in self.fractions:  # subsampled train: subset is fine
            units = units & assigned if assigned <= units else units
        if units != assigned:
            missing = sorted(units - assigned)[:5]
            extra = sorted(assigned - units)[:5]
            raise ValueError(f"split does not match observations (missing={missing}, extra={extra})")

    def records(self) -> list[dict]:
        return [
            {"unit": self.unit, "unit_id": uid, "partition": p}
            for p in PARTITIONS
            for uid in self.partitions.get(p, ())
        ]

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "unit": self.unit,
            "seed": self.seed,
            "fractions": dict(self.fractions),
            "partitions": {k: list(v) for k, v in self.partitions.items()},
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> SplitPlan:
        return cls(
            policy=d["policy"],
            unit=d["unit"],
            partitions={k: tuple(v) for k, v in d["partitions"].items()},
            seed=d.get("seed"),
            fractions=dict(d.get("fractions", {})),
        )


def _allocate(n: int, fractions: Mapping[str, float]) -> dict[str, int]:
    fr = {p: float(fractions.get(p, 0.0)) for p in PARTITIONS}
    total = sum(fr.values())
    if total <= 0 or any(v < 0 for v in fr.values()):
        raise ValueError("split fractions must be non-negative and sum > 0")
    counts = {p: int(np.floor(n * fr[p] / total)) for p in PARTITIONS}
    # every requested partition receives at least one unit when possible
    for p in PARTITIONS:
        if fr[p] > 0 and counts[p] == 0 and n >= sum(1 for v in fr.values() if v > 0):
            counts[p] = 1
    counts["train"] = n - counts["validation"] - counts["test"]
    if counts["train"] < 1:
        raise ValueError(f"not enough units ({n}) for fractions {dict(fractions)}")
    return counts


DEFAULT_FRACTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}


def make_split(
    obs: ObservationSet,
    *,
    policy: str | None = None,
    fractions: Mapping[str, float] | None = None,
    seed: int = 0,
) -> SplitPlan:
    """Create a split. Defaults: grouped for trajectories, random rows otherwise."""
    fractions = dict(fractions or DEFAULT_FRACTIONS)
    if policy is None or policy == "auto":
        policy = "grouped" if obs.layout == "trajectory" else "random_rows"
    if policy == "grouped":
        if obs.group_ids is None:
            raise ValueError("grouped split requires group IDs")
        units = np.array(sorted(set(obs.group_ids.tolist())))
        unit = "group"
    else:
        units = obs.sample_ids.copy()
        unit = "sample"
    counts = _allocate(len(units), fractions)
    if policy == "temporal":
        if obs.time is None:
            raise ValueError("temporal split requires a time variable")
        order = np.argsort(obs.columns[obs.time], kind="stable")
        ordered = units[order]
    else:
        rng = np.random.default_rng(seed)
        ordered = units[rng.permutation(len(units))]
    n_tr, n_va = counts["train"], counts["validation"]
    parts = {
        "train": tuple(sorted(ordered[:n_tr].tolist())),
        "validation": tuple(sorted(ordered[n_tr:n_tr + n_va].tolist())),
        "test": tuple(sorted(ordered[n_tr + n_va:].tolist())),
    }
    return SplitPlan(policy=policy, unit=unit, partitions=parts, seed=seed, fractions=fractions)


def subsample_train(split: SplitPlan, fraction: float, *, seed: int) -> SplitPlan:
    """Keep a deterministic ``fraction`` of the training units (nested across fractions:
    one permutation per seed, prefix kept); validation and test are unchanged, so arms at
    different fractions share their evaluation data."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return split
    ids = sorted(split.ids("train"))
    order = np.random.default_rng(seed).permutation(len(ids))
    keep = max(1, int(round(fraction * len(ids))))
    kept = tuple(sorted(ids[i] for i in order[:keep]))
    parts = {**split.partitions, "train": kept}
    return SplitPlan(split.policy, split.unit, parts, split.seed,
                     {**split.fractions, "train_fraction_of_train": fraction})
