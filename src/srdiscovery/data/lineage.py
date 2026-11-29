"""Per-variable provenance (observed, derived, reconstructed, synthetic)."""

from __future__ import annotations

from dataclasses import dataclass, field

ORIGINS = ("observed", "derived", "reconstructed", "synthetic")


@dataclass
class DataLineage:
    """Maps variable IDs to their origin, transform ID and source variables.

    Per-sample masks (e.g. completed frames) are stored as named boolean
    arrays in ``masks`` keyed by ``"<variable>:<mask name>"``.
    """

    records: dict[str, dict] = field(default_factory=dict)
    masks: dict[str, list[bool]] = field(default_factory=dict)

    def ensure(self, var: str) -> None:
        self.records.setdefault(var, {"origin": "observed", "transform": None, "sources": []})

    def record(self, var: str, *, origin: str, transform: str | None = None,
               sources: list[str] | None = None) -> None:
        if origin not in ORIGINS:
            raise ValueError(f"origin must be one of {ORIGINS}")
        self.records[var] = {"origin": origin, "transform": transform, "sources": list(sources or [])}

    def origin(self, var: str) -> str:
        return self.records.get(var, {"origin": "observed"})["origin"]

    def copy(self) -> DataLineage:
        return DataLineage({k: dict(v) for k, v in self.records.items()},
                           {k: list(v) for k, v in self.masks.items()})

    def to_dict(self) -> dict:
        return {"records": self.records, "masks": {k: len(v) for k, v in self.masks.items()}}
