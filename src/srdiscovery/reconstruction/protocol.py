"""Reconstructor contract: fit on declared training rows, transform available signals."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..data.schema import ObservationSet


@runtime_checkable
class Reconstructor(Protocol):
    reconstructor_id: str
    requires: str  # "ordered_trajectories" | "independent_events" | "any"

    def fit(self, obs: ObservationSet, train_mask: np.ndarray) -> Reconstructor: ...

    def latent_columns(self, obs: ObservationSet) -> dict[str, np.ndarray]: ...

    def to_dict(self) -> dict: ...


def add_latents(obs: ObservationSet, rec: Reconstructor) -> tuple[ObservationSet, list[str]]:
    from ..data.schema import VariableSpec

    out = obs
    names = []
    for name, values in rec.latent_columns(obs).items():
        out = out.with_column(VariableSpec(name, "input", f"latent {name}", "unknown"), values,
                              origin="reconstructed", transform=rec.reconstructor_id,
                              source=list(rec.to_dict().get("features", [])))
        names.append(name)
    return out, names
