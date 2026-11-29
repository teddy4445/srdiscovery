"""Interface-crossing event pipeline for particles settling through stratified fluids.

Steps: fit the density profile; smooth the trajectory and differentiate by
local least squares (Savitzky–Golay); detect interface entry ``t0``; estimate
the lower-layer terminal velocity ``V2``; accept a post-interface minimum of
``|V|``; classify the trajectory as ``minimum`` / ``bouncing`` /
``no_minimum``; compute the retention time ``tau_r = t_rec - t0`` with the
recovery tolerance ``|V - V2| <= eps_V |V2|``. Records that never recover
are reported with ``retention_time = None`` and a ``censored`` reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EVENT_CLASSES = ("minimum", "bouncing", "no_minimum", "undetermined")


def density_profile(y: np.ndarray, rho1: float, rho2: float, href: float, h: float) -> np.ndarray:
    """Two-layer tanh profile with interface centre ``href`` and width ``h``."""
    return rho1 + 0.5 * (rho2 - rho1) * (1.0 + np.tanh(2.0 * (y - href) / h))


def fit_density_profile(y: np.ndarray, rho: np.ndarray) -> dict:
    from scipy.optimize import least_squares

    y, rho = np.asarray(y, float), np.asarray(rho, float)
    x0 = [rho[: max(1, len(rho) // 10)].mean(), rho[-max(1, len(rho) // 10):].mean(),
          float(y[np.argmin(np.abs(rho - 0.5 * (rho.min() + rho.max())))]),
          0.1 * float(np.ptp(y))]
    res = least_squares(lambda p: density_profile(y, *p) - rho, x0,
                        bounds=([-np.inf, -np.inf, y.min(), 1e-9], [np.inf, np.inf, y.max(),
                                                                     np.ptp(y)]))
    rho1, rho2, href, h = res.x
    return {"rho1": float(rho1), "rho2": float(rho2), "href": float(href), "h": float(abs(h)),
            "rmse": float(np.sqrt(np.mean(res.fun ** 2)))}


def smooth_and_differentiate(t: np.ndarray, y: np.ndarray, *, window: int = 11,
                             polyorder: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Local least-squares (Savitzky–Golay) smoothing and first derivative.

    Requires uniformly sampled ``t``.
    """
    from scipy.signal import savgol_filter

    t = np.asarray(t, float)
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-6):
        raise ValueError("smooth_and_differentiate needs uniform sampling")
    window = min(window if window % 2 else window + 1, len(t) - (1 - len(t) % 2))
    ys = savgol_filter(y, window, polyorder)
    v = savgol_filter(y, window, polyorder, deriv=1, delta=float(dt[0]))
    return ys, v


@dataclass(frozen=True)
class EventRecord:
    trajectory_id: str
    event_class: str
    t0: float | None
    v2: float | None
    t_min: float | None
    v_min: float | None
    t_rec: float | None
    retention_time: float | None
    status: str  # "ok" | "censored" | "no_entry"
    reason: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def classify(t: np.ndarray, v: np.ndarray, *, t0: float, v2: float, eps_v: float = 0.05,
             trajectory_id: str = "") -> EventRecord:
    """Apply the minimum / bouncing / no-minimum rules after interface entry."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    after = np.flatnonzero(t > t0)
    tol = eps_v * abs(v2)
    if after.size < 3:
        return EventRecord(trajectory_id, "no_minimum", t0, v2, None, None, None, None, "censored",
                           "record ends at interface entry")
    va = np.abs(v[after])
    # accepted minimum: interior local minimum of |V| clearly below the recovery band
    interior = [i for i in range(1, len(after) - 1) if va[i] <= va[i - 1] and va[i] <= va[i + 1]]
    sign_rev = bool(np.any(v[after] < 0)) if v2 > 0 else bool(np.any(v[after] > 0))
    cands = [i for i in interior if va[i] < abs(v2) - tol]
    if sign_rev:
        k = int(np.argmin(v[after])) if v2 > 0 else int(np.argmax(v[after]))
        cls = "bouncing"
    elif cands:
        k = min(cands, key=lambda i: va[i])
        cls = "minimum"
    else:
        return EventRecord(trajectory_id, "no_minimum", t0, v2, None, None, None, None, "ok",
                           "no resolvable post-interface minimum")
    i_min = after[k]
    rec = np.flatnonzero((t > t[i_min]) & (np.abs(v - v2) <= tol))
    if rec.size == 0:
        return EventRecord(trajectory_id, cls, t0, v2, float(t[i_min]), float(v[i_min]), None,
                           None, "censored", "no recovery to the lower-layer velocity before "
                                             "the end of the record")
    t_rec = float(t[rec[0]])
    return EventRecord(trajectory_id, cls, t0, v2, float(t[i_min]), float(v[i_min]), t_rec,
                       t_rec - t0, "ok")


def process_trajectory(t: np.ndarray, y: np.ndarray, *, href: float, h: float,
                       eps_v: float = 0.05, tail_fraction: float = 0.15, window: int = 11,
                       polyorder: int = 3, trajectory_id: str = "",
                       v2: float | None = None) -> EventRecord:
    """Process one trajectory. ``v2`` (lower-layer terminal velocity) is
    estimated from the record tail unless given; if the tail has not settled
    (relative spread above ``eps_v``) the record is reported as censored."""
    ys, v = smooth_and_differentiate(t, y, window=window, polyorder=polyorder)
    inside = np.flatnonzero((ys >= href - h / 2) & (ys <= href + h / 2))
    if inside.size == 0:
        return EventRecord(trajectory_id, "no_minimum", None, None, None, None, None, None,
                           "no_entry", "particle never entered the interface interval")
    t0 = float(t[inside[0]])
    if v2 is None:
        n_tail = max(3, int(len(t) * tail_fraction))
        tail = v[-n_tail:]
        v2 = float(np.mean(tail))
        if np.ptp(tail) > eps_v * abs(v2):
            return EventRecord(trajectory_id, "undetermined", t0, None, None, None, None, None,
                               "censored", "record ends before the lower-layer terminal velocity "
                                           "is reached (no recovery observable)")
    return classify(t, v, t0=t0, v2=v2, eps_v=eps_v, trajectory_id=trajectory_id)
