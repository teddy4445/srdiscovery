"""Field views: long-format (run, t, x) rows <-> dense arrays, and FieldBatch."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .schema import ObservationSet


@dataclass
class RunField:
    run: str
    t: np.ndarray
    grid: np.ndarray
    values: dict[str, np.ndarray]  # name -> [n_t, n_x]
    sample_ids: np.ndarray  # [n_t, n_x]


def fields_1d(obs: ObservationSet, states: list[str], coordinate: str = "x",
              rows: np.ndarray | None = None) -> list[RunField]:
    """Dense ``[t, x]`` arrays per run (runs sorted by ID, times and coordinates ascending)."""
    if obs.group_ids is None or obs.time is None:
        raise ValueError("field data needs group (run) ids and a time column")
    sel = np.ones(len(obs), bool) if rows is None else np.asarray(rows, bool)
    out = []
    for r in sorted(set(obs.group_ids[sel].tolist())):
        m = sel & (obs.group_ids == r)
        t = obs.columns[obs.time][m]
        x = obs.columns[coordinate][m]
        ts, xs = np.unique(t), np.unique(x)
        it, ix = np.searchsorted(ts, t), np.searchsorted(xs, x)
        if len(t) != len(ts) * len(xs):
            raise ValueError(f"run {r}: observations are not a full (t, x) grid")
        vals = {}
        for s in states:
            a = np.empty((len(ts), len(xs)))
            a[it, ix] = obs.columns[s][m]
            vals[s] = a
        ids = np.empty((len(ts), len(xs)), dtype=object)
        ids[it, ix] = obs.sample_ids[m]
        out.append(RunField(r, ts, xs, vals, ids))
    return out


ORIGINS = ("observed", "synthetic")


@dataclass
class FieldBatch:
    """Fields ``[run, channel, time, height, width]`` with per-frame origin masks."""

    data: np.ndarray
    channels: tuple[str, ...]
    times: np.ndarray
    run_ids: tuple[str, ...]
    observed: np.ndarray = field(default=None)  # type: ignore[arg-type]  # [run, time] bool; True = measured frame

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, float)
        if self.data.ndim != 5:
            raise ValueError("FieldBatch data must be [run, channel, time, height, width]")
        r, c, t, _, _ = self.data.shape
        if len(self.channels) != c or len(self.times) != t or len(self.run_ids) != r:
            raise ValueError("FieldBatch axis metadata does not match data shape")
        if self.observed is None:
            self.observed = np.ones((r, t), bool)
        self.observed = np.asarray(self.observed, bool)
        if self.observed.shape != (r, t):
            raise ValueError("observed mask must be [run, time]")

    def subset(self, runs: list[int]) -> FieldBatch:
        return FieldBatch(self.data[runs], self.channels, self.times,
                          tuple(self.run_ids[i] for i in runs), self.observed[runs])


def fields_2d(obs: ObservationSet, channels: list[str], *, coords: tuple[str, str] = ("x", "y"),
              rows: np.ndarray | None = None) -> FieldBatch:
    """Dense ``FieldBatch`` from long-format (run, t, x, y) rows on a full grid."""
    if obs.group_ids is None or obs.time is None:
        raise ValueError("field data needs group (run) ids and a time column")
    sel = np.ones(len(obs), bool) if rows is None else np.asarray(rows, bool)
    runs = sorted(set(obs.group_ids[sel].tolist()))
    t_all = np.unique(obs.columns[obs.time][sel])
    gx = np.unique(obs.columns[coords[0]][sel])
    gy = np.unique(obs.columns[coords[1]][sel])
    data = np.full((len(runs), len(channels), len(t_all), len(gx), len(gy)), np.nan)
    for r, rid in enumerate(runs):
        m = sel & (obs.group_ids == rid)
        it = np.searchsorted(t_all, obs.columns[obs.time][m])
        ix = np.searchsorted(gx, obs.columns[coords[0]][m])
        iy = np.searchsorted(gy, obs.columns[coords[1]][m])
        for c, ch in enumerate(channels):
            data[r, c, it, ix, iy] = obs.columns[ch][m]
    if np.isnan(data).any():
        raise ValueError("observations are not a full (run, t, x, y) grid")
    return FieldBatch(data, tuple(channels), t_all, tuple(runs))
