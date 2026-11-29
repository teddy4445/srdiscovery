"""Observation containers with explicit identities, roles and units."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .lineage import DataLineage

ROLES = ("input", "target", "state", "parameter", "coordinate", "time", "exogenous", "id", "group")
UNKNOWN_UNITS = "unknown"


@dataclass(frozen=True)
class VariableSpec:
    """A variable with a stable ID, role, units (or explicit ``"unknown"``) and domain."""

    id: str
    role: str = "input"
    name: str | None = None
    units: str = UNKNOWN_UNITS
    domain: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}; expected one of {ROLES}")
        if not self.id.isidentifier():
            raise ValueError(f"variable id {self.id!r} must be a valid identifier")

    @property
    def display_name(self) -> str:
        return self.name or self.id

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "role": self.role,
            "name": self.display_name,
            "units": self.units,
            "domain": list(self.domain) if self.domain else None,
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> VariableSpec:
        dom = d.get("domain")
        return cls(
            id=d["id"],
            role=d.get("role", "input"),
            name=d.get("name"),
            units=d.get("units") or UNKNOWN_UNITS,
            domain=(float(dom[0]), float(dom[1])) if dom else None,
        )


@dataclass(frozen=True)
class Trajectory:
    group_id: str
    sample_ids: np.ndarray
    t: np.ndarray
    states: dict[str, np.ndarray]

    def matrix(self, order: Sequence[str]) -> np.ndarray:
        return np.column_stack([self.states[s] for s in order])


@dataclass(frozen=True)
class TrajectoryBatch:
    """Ragged batch of trajectories ``[run, time, channel]`` keyed by group ID."""

    trajectories: tuple[Trajectory, ...]
    state_order: tuple[str, ...]
    time_variable: str

    def __len__(self) -> int:
        return len(self.trajectories)

    def __iter__(self):
        return iter(self.trajectories)

    @property
    def group_ids(self) -> list[str]:
        return [tr.group_id for tr in self.trajectories]


@dataclass
class ObservationSet:
    """Long-format observations: one row per sample, with stable sample IDs.

    ``layout`` is ``"tabular"`` (independent rows) or ``"trajectory"`` (rows
    grouped by ``group_ids`` and ordered by the ``time`` variable).
    """

    variables: list[VariableSpec]
    columns: dict[str, np.ndarray]
    sample_ids: np.ndarray
    group_ids: np.ndarray | None = None
    layout: str = "tabular"
    time: str | None = None
    dataset_id: str = "unnamed"
    version: str = "0"
    lineage: DataLineage = field(default_factory=DataLineage)

    def __post_init__(self) -> None:
        n = len(self.sample_ids)
        self.sample_ids = np.asarray(self.sample_ids).astype(str)
        if len(set(self.sample_ids.tolist())) != n:
            raise ValueError("sample_ids must be unique")
        for k, v in self.columns.items():
            arr = np.asarray(v, dtype=float)
            if arr.shape != (n,):
                raise ValueError(f"column {k!r} has shape {arr.shape}, expected ({n},)")
            self.columns[k] = arr
        if self.group_ids is not None:
            self.group_ids = np.asarray(self.group_ids).astype(str)
            if self.group_ids.shape != (n,):
                raise ValueError("group_ids must align with sample_ids")
        if self.layout not in ("tabular", "trajectory"):
            raise ValueError("layout must be 'tabular' or 'trajectory'")
        if self.layout == "trajectory":
            if self.group_ids is None or self.time is None:
                raise ValueError("trajectory layout requires group_ids and a time variable")
        ids = {v.id for v in self.variables}
        missing = ids - set(self.columns)
        if missing:
            raise ValueError(f"variables without columns: {sorted(missing)}")
        for spec in self.variables:
            self.lineage.ensure(spec.id)

    # -- accessors -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.sample_ids)

    def var(self, vid: str) -> VariableSpec:
        for v in self.variables:
            if v.id == vid:
                return v
        raise KeyError(vid)

    def ids_with_role(self, *roles: str) -> list[str]:
        return [v.id for v in self.variables if v.role in roles]

    def bindings(self, names: Iterable[str] | None = None, mask: np.ndarray | None = None) -> dict:
        names = list(names) if names is not None else list(self.columns)
        sel = slice(None) if mask is None else mask
        return {k: self.columns[k][sel] for k in names}

    def units(self) -> dict[str, str]:
        return {v.id: v.units for v in self.variables}

    def subset(self, mask: np.ndarray) -> ObservationSet:
        mask = np.asarray(mask, dtype=bool)
        return ObservationSet(
            variables=list(self.variables),
            columns={k: v[mask] for k, v in self.columns.items()},
            sample_ids=self.sample_ids[mask],
            group_ids=None if self.group_ids is None else self.group_ids[mask],
            layout=self.layout,
            time=self.time,
            dataset_id=self.dataset_id,
            version=self.version,
            lineage=self.lineage,
        )

    def with_column(self, spec: VariableSpec, values: np.ndarray, *, origin: str,
                    transform: str | None = None, source: Sequence[str] = ()) -> ObservationSet:
        cols = dict(self.columns)
        cols[spec.id] = np.asarray(values, dtype=float)
        lineage = self.lineage.copy()
        lineage.record(spec.id, origin=origin, transform=transform, sources=list(source))
        return ObservationSet(
            variables=[v for v in self.variables if v.id != spec.id] + [spec],
            columns=cols,
            sample_ids=self.sample_ids,
            group_ids=self.group_ids,
            layout=self.layout,
            time=self.time,
            dataset_id=self.dataset_id,
            version=self.version,
            lineage=lineage,
        )

    def trajectories(self, states: Sequence[str] | None = None) -> TrajectoryBatch:
        if self.layout != "trajectory":
            raise ValueError("observation set is not trajectory-structured")
        assert self.group_ids is not None and self.time is not None
        states = list(states) if states is not None else self.ids_with_role("state")
        out = []
        for gid in sorted(set(self.group_ids.tolist()), key=_natural_key):
            idx = np.flatnonzero(self.group_ids == gid)
            idx = idx[np.argsort(self.columns[self.time][idx], kind="stable")]
            out.append(Trajectory(
                group_id=gid,
                sample_ids=self.sample_ids[idx],
                t=self.columns[self.time][idx],
                states={s: self.columns[s][idx] for s in states},
            ))
        return TrajectoryBatch(tuple(out), tuple(states), self.time)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.dataset_id.encode())
        h.update(self.version.encode())
        h.update("\x00".join(self.sample_ids.tolist()).encode())
        if self.group_ids is not None:
            h.update("\x00".join(self.group_ids.tolist()).encode())
        for k in sorted(self.columns):
            h.update(k.encode())
            h.update(np.ascontiguousarray(self.columns[k], dtype="<f8").tobytes())
        return h.hexdigest()

    # -- I/O ---------------------------------------------------------------------
    def to_arrow(self):
        import pyarrow as pa

        data = {"sample_id": self.sample_ids}
        if self.group_ids is not None:
            data["group_id"] = self.group_ids
        data.update(self.columns)
        return pa.table(data)

    @classmethod
    def from_columns(
        cls,
        data: Any,
        *,
        target: str | Sequence[str] | None = None,
        inputs: Sequence[str] | None = None,
        sample_id: str | None = None,
        group: str | None = None,
        time: str | None = None,
        states: Sequence[str] | None = None,
        units: Mapping[str, str] | None = None,
        dataset_id: str = "in_memory",
    ) -> ObservationSet:
        """Build observations from in-memory columns: a mapping of name -> 1-D array, a
        ``pandas.DataFrame`` or a ``pyarrow.Table``. Role rules match ``from_csv``;
        ``group`` and ``time`` together give a trajectory layout."""
        if hasattr(data, "column_names") and hasattr(data, "column"):      # pyarrow
            raw = {c: data.column(c).to_numpy(zero_copy_only=False) for c in data.column_names}
        elif hasattr(data, "columns") and hasattr(data, "to_numpy"):      # pandas
            raw = {str(c): data[c].to_numpy() for c in data.columns}
        elif isinstance(data, Mapping):
            raw = {str(k): np.asarray(v) for k, v in data.items()}
        else:
            raise TypeError("data must be a mapping, a pandas.DataFrame or a pyarrow.Table")
        names = list(raw)
        targets = [target] if isinstance(target, str) else list(target or [])
        for t in [*targets, *(states or []), *([time] if time else [])]:
            if t not in raw:
                raise KeyError(f"column {t!r} not in {names}")
        id_cols = [c for c in names if c == "id" or c.endswith("_id")]
        sample_col = sample_id or ("sample_id" if "sample_id" in raw else None)
        exclude = set(targets) | set(id_cols) | {group, time, sample_col} | set(states or [])
        if inputs is None:
            inputs = [c for c in names if c not in exclude
                      and np.issubdtype(np.asarray(raw[c]).dtype, np.number)]
        units = dict(units or {})
        variables = [VariableSpec(c, "input", units=units.get(c, UNKNOWN_UNITS)) for c in inputs]
        variables += [VariableSpec(c, "state", units=units.get(c, UNKNOWN_UNITS))
                      for c in states or []]
        variables += [VariableSpec(c, "target", units=units.get(c, UNKNOWN_UNITS)) for c in targets]
        if time:
            variables.append(VariableSpec(time, "time", units=units.get(time, UNKNOWN_UNITS)))
        cols = {v.id: np.asarray(raw[v.id], dtype=float) for v in variables}
        n = len(next(iter(cols.values()))) if cols else 0
        sids = (np.asarray(raw[sample_col]).astype(str) if sample_col
                else np.array([f"row{i}" for i in range(n)]))
        gids = np.asarray(raw[group]).astype(str) if group else None
        return cls(variables=variables, columns=cols, sample_ids=sids, group_ids=gids,
                   layout="trajectory" if (group and time) else "tabular", time=time,
                   dataset_id=dataset_id)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        target: str | Sequence[str] | None = None,
        inputs: Sequence[str] | None = None,
        sample_id: str | None = None,
        group: str | None = None,
        time: str | None = None,
        states: Sequence[str] | None = None,
        units: Mapping[str, str] | None = None,
        dataset_id: str | None = None,
    ) -> ObservationSet:
        """Read a CSV. Columns named ``*_id`` / ``id`` are treated as identifiers.

        Inputs default to all remaining numeric columns other than the
        target(s), the identifiers, the group and the time column.
        """
        import pyarrow.csv as pacsv

        table = pacsv.read_csv(str(path))
        names = list(table.column_names)
        targets = [target] if isinstance(target, str) else list(target or [])
        for t in targets:
            if t not in names:
                raise KeyError(f"target column {t!r} not in {names}")
        id_cols = [c for c in names if c == "id" or c.endswith("_id")]
        sample_col = sample_id or ("sample_id" if "sample_id" in names else None)
        exclude = set(targets) | set(id_cols) | {group, time} | set(states or [])
        if inputs is None:
            inputs = [
                c for c in names
                if c not in exclude and _is_numeric(table.column(c).type)
            ]
        units = dict(units or {})
        variables: list[VariableSpec] = []
        for c in inputs:
            variables.append(VariableSpec(c, "input", units=units.get(c, UNKNOWN_UNITS)))
        for c in states or []:
            variables.append(VariableSpec(c, "state", units=units.get(c, UNKNOWN_UNITS)))
        for c in targets:
            variables.append(VariableSpec(c, "target", units=units.get(c, UNKNOWN_UNITS)))
        if time:
            variables.append(VariableSpec(time, "time", units=units.get(time, UNKNOWN_UNITS)))
        cols = {v.id: np.asarray(table.column(v.id).to_numpy(), dtype=float) for v in variables}
        n = table.num_rows
        sids = (
            np.asarray(table.column(sample_col).to_pylist()).astype(str)
            if sample_col else np.array([f"row{i}" for i in range(n)])
        )
        gids = np.asarray(table.column(group).to_pylist()).astype(str) if group else None
        return cls(
            variables=variables,
            columns=cols,
            sample_ids=sids,
            group_ids=gids,
            layout="trajectory" if (group and time) else "tabular",
            time=time,
            dataset_id=dataset_id or Path(path).stem,
            version=_file_sha(path)[:12],
        )


def _is_numeric(t) -> bool:
    import pyarrow.types as pat

    return pat.is_integer(t) or pat.is_floating(t)


def _file_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _natural_key(s: str):
    import re

    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]
