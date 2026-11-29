"""Spatio-temporal graphs over field observations.

Nodes are observation rows ``(run, t, x)`` in a deterministic order (sorted by
run, time, coordinate) and keep their stable sample IDs. Spatial edges join
the ``k`` nearest coordinates at the same time; temporal edges join the same
coordinate at consecutive times. Edges never cross runs, so graphs respect
grouped split boundaries.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ..data.schema import ObservationSet


@dataclass
class SpatiotemporalGraph:
    node_ids: np.ndarray
    run: np.ndarray
    t: np.ndarray
    x: np.ndarray
    adjacency: sparse.csr_matrix  # symmetric, no self loops
    shape: dict  # run -> (n_t, n_x)

    def normalized(self) -> sparse.csr_matrix:
        A = self.adjacency + sparse.eye(self.adjacency.shape[0], format="csr")
        d = np.asarray(A.sum(1)).ravel()
        Dm = sparse.diags(1.0 / np.sqrt(d))
        return (Dm @ A @ Dm).tocsr()

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update("\x00".join(self.node_ids.tolist()).encode())
        h.update(np.asarray(self.adjacency.indices).tobytes())
        h.update(np.asarray(self.adjacency.indptr).tobytes())
        return h.hexdigest()[:16]

    def temporal_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Index pairs (i at t, j at t+1) for the same run and coordinate."""
        a, b = [], []
        pos = {}
        for i, key in enumerate(zip(self.run.tolist(), self.t.tolist(), self.x.tolist())):
            pos[key] = i
        times = {r: np.unique(self.t[self.run == r]) for r in np.unique(self.run)}
        for i, (r, tt, xx) in enumerate(zip(self.run.tolist(), self.t.tolist(), self.x.tolist())):
            ts = times[r]
            k = int(np.searchsorted(ts, tt))
            if k + 1 < len(ts):
                j = pos.get((r, ts[k + 1], xx))
                if j is not None:
                    a.append(i)
                    b.append(j)
        return np.array(a, int), np.array(b, int)


class SpatiotemporalGraphBuilder:
    def __init__(self, coordinate: str = "x", k_spatial: int = 2) -> None:
        self.coordinate = coordinate
        self.k_spatial = k_spatial

    def build(self, obs: ObservationSet, rows: np.ndarray | None = None) -> SpatiotemporalGraph:
        if obs.group_ids is None or obs.time is None:
            raise ValueError("graph construction needs runs (group IDs) and a time variable")
        idx = np.arange(len(obs)) if rows is None else np.flatnonzero(rows)
        run, t, x = obs.group_ids[idx], obs.columns[obs.time][idx], obs.columns[self.coordinate][idx]
        order = np.lexsort((x, t, run))
        idx, run, t, x = idx[order], run[order], t[order], x[order]
        n = len(idx)
        rows_, cols_ = [], []
        shape = {}
        for r in sorted(set(run.tolist())):
            sel = np.flatnonzero(run == r)
            ts, xs = np.unique(t[sel]), np.unique(x[sel])
            shape[r] = (len(ts), len(xs))
            # spatial neighbours (same time)
            for tt in ts:
                at = sel[t[sel] == tt]
                xo = np.argsort(x[at], kind="stable")
                at = at[xo]
                for off in range(1, self.k_spatial // 2 + 1):
                    rows_ += at[:-off].tolist()
                    cols_ += at[off:].tolist()
            # temporal neighbours (same coordinate)
            for xx in xs:
                ax = sel[x[sel] == xx]
                ax = ax[np.argsort(t[ax], kind="stable")]
                rows_ += ax[:-1].tolist()
                cols_ += ax[1:].tolist()
        A = sparse.coo_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(n, n))
        A = ((A + A.T) > 0).astype(float).tocsr()
        return SpatiotemporalGraph(obs.sample_ids[idx], run, t, x, A, shape)
