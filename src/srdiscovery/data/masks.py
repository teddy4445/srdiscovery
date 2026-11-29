"""Observation masks: which variables are hidden from search.

A mask removes hidden columns from the observations that search (and any
reconstructor) can see. The clean hidden values are returned separately and
may only be routed to evaluation (e.g. to evaluate a reference law).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import ObservationSet


@dataclass(frozen=True)
class MaskSpec:
    mask_id: str
    hidden: tuple[str, ...] = ()
    kind: str = "static"  # "static" (run-level parameters) | "dynamic" (states) | "mixed"

    def __post_init__(self) -> None:
        if self.kind not in ("static", "dynamic", "mixed"):
            raise ValueError("mask kind must be static, dynamic or mixed")

    def apply(self, obs: ObservationSet) -> tuple[ObservationSet, dict[str, np.ndarray]]:
        missing = [h for h in self.hidden if h not in obs.columns]
        if missing:
            raise KeyError(f"mask {self.mask_id!r} hides unknown variables {missing}")
        if any(obs.var(h).role == "target" for h in self.hidden):
            raise ValueError("the target cannot be masked")
        hidden = {h: obs.columns[h].copy() for h in self.hidden}
        kept = ObservationSet(
            variables=[v for v in obs.variables if v.id not in self.hidden],
            columns={k: v for k, v in obs.columns.items() if k not in self.hidden},
            sample_ids=obs.sample_ids, group_ids=obs.group_ids, layout=obs.layout, time=obs.time,
            dataset_id=obs.dataset_id, version=obs.version, lineage=obs.lineage.copy())
        return kept, hidden

    def to_dict(self) -> dict:
        return {"mask_id": self.mask_id, "hidden": list(self.hidden), "kind": self.kind}

    @classmethod
    def from_dict(cls, d: dict) -> MaskSpec:
        return cls(d["mask_id"], tuple(d.get("hidden", ())), d.get("kind", "static"))


FULL = MaskSpec("full", ())
