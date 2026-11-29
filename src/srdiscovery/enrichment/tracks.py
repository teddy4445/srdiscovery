"""Physical tracks for generative enrichment: SR rows, physics projection, validity metrics.

A track names the channels the generator completes (``dynamic``), the conditioning maps
copied from measured frames (``static``), per-run scalars (``scalars``) and channels
that only evaluation may read (``evaluation_only``). It builds SR rows from completed
sequences, applies its physics projection to generated frames (the physics corrector's
physics stage) and computes physical-validity metrics.

Tracks: ``heat_fourier`` (Fourier's law), ``navier_stokes`` (v-momentum),
``gravity_potential`` (softened inverse distance). The original ``heat_diffusivity``
toy track keeps its dedicated code path in ``srdiscovery.workflows.generative_enrichment``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _dx_c(a, dx, axis):
    """Central difference with one-sided edges (non-periodic)."""
    return np.gradient(a, dx, axis=axis)


class _Spectral:
    def __init__(self, n, dx):
        k = 2 * np.pi * np.fft.fftfreq(n, d=dx)
        if n % 2 == 0:
            k[n // 2] = 0.0  # Nyquist mode has no real odd derivative
        self.KX, self.KY = np.meshgrid(k, k, indexing="ij")
        K2 = self.KX ** 2 + self.KY ** 2
        self.K2 = K2
        self.K2i = np.where(K2 == 0, 0.0, 1.0 / np.where(K2 == 0, 1.0, K2))

    def d(self, a, axis):
        K = self.KX if axis == -2 else self.KY
        return np.real(np.fft.ifft2(1j * K * np.fft.fft2(a)))

    def lap(self, a):
        return np.real(np.fft.ifft2(-self.K2 * np.fft.fft2(a)))

    def pressure(self, u, v):
        ux, uy, vx, vy = self.d(u, -2), self.d(u, -1), self.d(v, -2), self.d(v, -1)
        rhs = -(ux ** 2 + 2 * uy * vx + vy ** 2)
        return np.real(np.fft.ifft2(-np.fft.fft2(rhs) * self.K2i))

    def project(self, u, v):
        """Helmholtz (Leray) projection onto divergence-free fields."""
        uh, vh = np.fft.fft2(u), np.fft.fft2(v)
        div = 1j * self.KX * uh + 1j * self.KY * vh
        uh = uh + 1j * self.KX * div * self.K2i
        vh = vh + 1j * self.KY * div * self.K2i
        return np.real(np.fft.ifft2(uh)), np.real(np.fft.ifft2(vh))


@dataclass
class Track:
    name: str
    dynamic: tuple
    static: tuple = ()
    scalars: tuple = ()
    evaluation_only: tuple = ()
    target: str = ""
    inputs: tuple = ()
    needs_time_derivative: bool = False

    @property
    def channels(self) -> tuple:
        return self.dynamic + self.static + self.evaluation_only

    # rows ---------------------------------------------------------------------------
    def frame_rows(self, F: dict, t: np.ndarray, k: int, scal: dict, dx: float) -> dict:
        raise NotImplementedError

    def pair_rows(self, F: dict, t: np.ndarray, a: int, b: int, scal: dict, dx: float) -> dict:
        raise NotImplementedError

    def rows(self, F: dict, t: np.ndarray, observed: np.ndarray, scal: dict, dx: float,
             mode: str) -> list[tuple[str, dict]]:
        """``mode``: ``real_only`` (measured frames, or consecutive measured pairs for
        derivative tracks), ``all`` or ``synthetic`` (frames not measured)."""
        out = []
        nt = len(t)
        if mode == "real_only":
            oi = np.flatnonzero(observed)
            if self.needs_time_derivative:
                out = [(f"k{a:03d}-{b:03d}", self.pair_rows(F, t, a, b, scal, dx))
                       for a, b in zip(oi[:-1], oi[1:])]
            else:
                out = [(f"k{k:03d}", self.frame_rows(F, t, k, scal, dx)) for k in oi]
            return out
        ks = range(1, nt - 1) if self.needs_time_derivative else range(nt)
        for k in ks:
            if mode == "synthetic" and observed[k]:
                continue
            out.append((f"k{k:03d}", self.frame_rows(F, t, k, scal, dx)))
        return out

    # physics ---------------------------------------------------------------------------
    def project(self, F: dict, t: np.ndarray, observed: np.ndarray, scal: dict, dx: float,
                **opts) -> dict:
        return F

    def diagnostics(self, F: dict, t: np.ndarray, observed: np.ndarray, scal: dict,
                    dx: float) -> dict:
        return {}


class HeatFourier(Track):
    def __init__(self, target: str = "qx"):
        axis = "x" if target == "qx" else "y"
        super().__init__("heat_fourier", ("T", "qx", "qy"), ("k", "src"), (), (), target,
                         (f"dTd{axis}", "k"))

    def frame_rows(self, F, t, k, scal, dx):
        axis = -2 if self.target == "qx" else -1
        return {self.target: F[self.target][k], self.inputs[0]: _dx_c(F["T"][k], dx, axis),
                "k": F["k"][k]}

    def diagnostics(self, F, t, observed, scal, dx):
        gen = np.flatnonzero(~observed)
        if not len(gen):
            return {}
        T, qx, qy, k = F["T"], F["qx"], F["qy"], F["k"]
        fx = qx[gen] + k[gen] * _dx_c(T[gen], dx, -2)
        fy = qy[gen] + k[gen] * _dx_c(T[gen], dx, -1)
        fourier = float((np.sum(fx ** 2) + np.sum(fy ** 2))
                        / max(np.sum(qx[gen] ** 2) + np.sum(qy[gen] ** 2), 1e-30))
        inner = [g for g in gen if 0 < g < len(t) - 1]
        energy = None
        if inner:
            g = np.asarray(inner)
            Tt = (T[g + 1] - T[g - 1]) / (t[g + 1] - t[g - 1])[:, None, None]
            div = _dx_c(qx[g], dx, -2) + _dx_c(qy[g], dx, -1)
            r = Tt + div - F["src"][g]
            energy = float(np.mean(r ** 2) / max(np.var(F["src"][g]) + np.var(Tt), 1e-30))
        return {"fourier_residual": fourier, "energy_residual": energy}


class NavierStokes(Track):
    def __init__(self):
        super().__init__("navier_stokes", ("u", "v", "p"), (), ("nu",), (), "v_t",
                         ("adv_x", "adv_y", "p_y", "lap_v", "nu"), True)

    def _terms(self, u, v, p, nu, dx):
        S = _Spectral(u.shape[-1], dx)
        return {"adv_x": u * S.d(v, -2), "adv_y": v * S.d(v, -1), "p_y": S.d(p, -1),
                "lap_v": S.lap(v), "nu": np.full(u.shape, nu)}

    def frame_rows(self, F, t, k, scal, dx):
        vt = (F["v"][k + 1] - F["v"][k - 1]) / (t[k + 1] - t[k - 1])
        return {"v_t": vt, **self._terms(F["u"][k], F["v"][k], F["p"][k], scal["nu"], dx)}

    def pair_rows(self, F, t, a, b, scal, dx):
        mid = {c: 0.5 * (F[c][a] + F[c][b]) for c in ("u", "v", "p")}
        vt = (F["v"][b] - F["v"][a]) / (t[b] - t[a])
        return {"v_t": vt, **self._terms(mid["u"], mid["v"], mid["p"], scal["nu"], dx)}

    def project(self, F, t, observed, scal, dx, **opts):
        S = _Spectral(F["u"].shape[-1], dx)
        F = {k: v.copy() for k, v in F.items()}
        for g in np.flatnonzero(~observed):
            u, v = S.project(F["u"][g], F["v"][g])
            F["u"][g], F["v"][g] = u, v
            F["p"][g] = S.pressure(u, v)
        return F

    def diagnostics(self, F, t, observed, scal, dx):
        gen = np.flatnonzero(~observed)
        if not len(gen):
            return {}
        S = _Spectral(F["u"].shape[-1], dx)
        div = [S.d(F["u"][g], -2) + S.d(F["v"][g], -1) for g in gen]
        grad = [np.hypot(S.d(F["u"][g], -2), S.d(F["v"][g], -1)) for g in gen]
        div_rel = float(np.sqrt(np.mean(np.square(div))) / max(np.sqrt(np.mean(np.square(grad))),
                                                                  1e-30))
        inner = [g for g in gen if 0 < g < len(t) - 1]
        mom = None
        if inner:
            res, var = [], []
            for g in inner:
                r = self.frame_rows(F, t, g, scal, dx)
                rhs = -r["adv_x"] - r["adv_y"] - r["p_y"] + scal["nu"] * r["lap_v"]
                res.append(np.mean((r["v_t"] - rhs) ** 2))
                var.append(np.var(r["v_t"]))
            mom = float(np.mean(res) / max(np.mean(var), 1e-30))
        gauge = float(np.mean([abs(np.mean(F["p"][g])) / max(np.std(F["p"][g]), 1e-30)
                               for g in gen]))
        return {"divergence_relative": div_rel, "momentum_residual": mom,
                "pressure_gauge_offset": gauge}


def soft_argmin(phi: np.ndarray, tau: float = 0.05) -> tuple[float, float]:
    """Source position as the softmax-weighted mean of the most negative potential."""
    lo = float(phi.min())
    w = np.exp(-(phi - lo) / (tau * max(abs(lo), 1e-12)))
    w = w / w.sum()
    i, j = np.meshgrid(np.arange(phi.shape[0]), np.arange(phi.shape[1]), indexing="ij")
    return float((w * i).sum()), float((w * j).sum())


class GravityPotential(Track):
    def __init__(self):
        super().__init__("gravity_potential", ("phi",), (), ("m", "eps"), ("xm", "ym"),
                         "r_soft", ("dx", "dy", "eps"))

    def frame_rows(self, F, t, k, scal, dx):
        phi = F["phi"][k]
        xm, ym = soft_argmin(phi)
        i, j = np.meshgrid(np.arange(phi.shape[0]), np.arange(phi.shape[1]), indexing="ij")
        with np.errstate(divide="ignore"):
            r = -scal["m"] / np.where(phi < 0, phi, np.nan)
        return {"r_soft": r, "dx": (i - xm) * dx, "dy": (j - ym) * dx,
                "eps": np.full(phi.shape, scal["eps"])}

    def project(self, F, t, observed, scal, dx, blend: float = 0.5, **opts):
        """Fit a constant-velocity trajectory to the soft-argmin positions of every frame
        and blend generated frames with the analytic single-mass potential."""
        F = {k: v.copy() for k, v in F.items()}
        pos = np.array([soft_argmin(F["phi"][k]) for k in range(len(t))])
        A = np.column_stack([np.ones_like(t), t])
        cx = np.linalg.lstsq(A, pos[:, 0], rcond=None)[0]
        cy = np.linalg.lstsq(A, pos[:, 1], rcond=None)[0]
        i, j = np.meshgrid(np.arange(F["phi"].shape[1]), np.arange(F["phi"].shape[2]),
                           indexing="ij")
        for g in np.flatnonzero(~observed):
            xm, ym = A[g] @ cx, A[g] @ cy
            ana = -scal["m"] / np.sqrt((i - xm) ** 2 + (j - ym) ** 2 + scal["eps"] ** 2)
            F["phi"][g] = (1 - blend) * F["phi"][g] + blend * ana
        return F

    def diagnostics(self, F, t, observed, scal, dx):
        gen = np.flatnonzero(~observed)
        if not len(gen) or "xm" not in F:
            return {}
        est = np.array([soft_argmin(F["phi"][g]) for g in gen])
        true = np.column_stack([F["xm"][gen, 0, 0], F["ym"][gen, 0, 0]])
        traj = float(np.sqrt(np.mean(np.sum((est - true) ** 2, 1))))
        allpos = np.array([soft_argmin(F["phi"][k]) for k in range(len(t))])
        A = np.column_stack([np.ones_like(t), t])
        vel = np.array([np.linalg.lstsq(A, allpos[:, c], rcond=None)[0][1] for c in (0, 1)])
        tv = np.array([np.polyfit(t, F[c][:, 0, 0], 1)[0] for c in ("xm", "ym")])
        vmin = float(np.mean([abs(F["phi"][g].min() + scal["m"] / scal["eps"])
                              / (scal["m"] / scal["eps"]) for g in gen]))
        return {"trajectory_rmse": traj,
                "velocity_error": float(np.linalg.norm(vel - tv) / max(np.linalg.norm(tv),
                                                                        1e-12)),
                "potential_depth_error": vmin}


def _interior(fluid: np.ndarray, margin: int = 2) -> np.ndarray:
    """Fluid cells at least ``margin`` cells from solid cells and the domain edges."""
    from scipy.ndimage import binary_erosion

    m = binary_erosion(fluid > 0.5, iterations=margin, border_value=0)
    return m


class NavierStokesObstacle(Track):
    """Cylinder-wake v-momentum (MAC-solver data, cell-centred fields, square cells).
    Rows use second-order finite differences in fluid cells at least two cells from the
    cylinder and the domain edges; the physics stage zeroes velocities in solid cells and
    re-gauges the pressure to zero mean over the fluid."""

    def __init__(self):
        super().__init__("navier_stokes_obstacle", ("u", "v", "p"), ("fluid", "sdf"), ("nu",),
                         (), "v_t", ("adv_x", "adv_y", "p_y", "lap_v", "nu"), True)

    @staticmethod
    def _lap(a, dx):
        p = np.pad(a, 1, mode="edge")
        return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * a) / dx ** 2

    def _terms(self, u, v, p, fluid, nu, dx):
        out = {"adv_x": u * _dx_c(v, dx, -2), "adv_y": v * _dx_c(v, dx, -1),
               "p_y": _dx_c(p, dx, -1), "lap_v": self._lap(v, dx), "nu": np.full(u.shape, nu)}
        bad = ~_interior(fluid)
        return {k: np.where(bad, np.nan, val) for k, val in out.items()}

    def frame_rows(self, F, t, k, scal, dx):
        vt = (F["v"][k + 1] - F["v"][k - 1]) / (t[k + 1] - t[k - 1])
        return {"v_t": vt, **self._terms(F["u"][k], F["v"][k], F["p"][k], F["fluid"][k],
                                         scal["nu"], dx)}

    def pair_rows(self, F, t, a, b, scal, dx):
        mid = {c: 0.5 * (F[c][a] + F[c][b]) for c in ("u", "v", "p")}
        vt = (F["v"][b] - F["v"][a]) / (t[b] - t[a])
        return {"v_t": vt, **self._terms(mid["u"], mid["v"], mid["p"], F["fluid"][a],
                                         scal["nu"], dx)}

    def project(self, F, t, observed, scal, dx, **opts):
        F = {k: v.copy() for k, v in F.items()}
        for g in np.flatnonzero(~observed):
            solid = F["fluid"][g] < 0.5
            F["u"][g][solid] = 0.0
            F["v"][g][solid] = 0.0
            F["p"][g][~solid] -= F["p"][g][~solid].mean()
            F["p"][g][solid] = 0.0
        return F

    def diagnostics(self, F, t, observed, scal, dx):
        gen = np.flatnonzero(~observed)
        if not len(gen):
            return {}
        inner = _interior(F["fluid"][0])
        solid = F["fluid"][0] < 0.5
        div, grad, solid_v, gauge = [], [], [], []
        for g in gen:
            ux, vy = _dx_c(F["u"][g], dx, -2), _dx_c(F["v"][g], dx, -1)
            div.append(np.mean((ux + vy)[inner] ** 2))
            grad.append(np.mean((ux ** 2 + vy ** 2)[inner]))
            sp = np.hypot(F["u"][g], F["v"][g])
            solid_v.append(float(np.sqrt(np.mean(sp[solid] ** 2)) / max(sp[~solid].max(), 1e-30))
                           if solid.any() else 0.0)
            pf = F["p"][g][~solid]
            gauge.append(abs(pf.mean()) / max(pf.std(), 1e-30))
        mom = None
        inner_t = [g for g in gen if 0 < g < len(t) - 1]
        if inner_t:
            res, var = [], []
            for g in inner_t:
                r = self.frame_rows(F, t, g, scal, dx)
                rhs = -r["adv_x"] - r["adv_y"] - r["p_y"] + scal["nu"] * r["lap_v"]
                ok = np.isfinite(rhs)
                res.append(np.mean((r["v_t"][ok] - rhs[ok]) ** 2))
                var.append(np.var(r["v_t"][ok]))
            mom = float(np.mean(res) / max(np.mean(var), 1e-30))
        return {"divergence_relative": float(np.sqrt(np.mean(div) / max(np.mean(grad), 1e-30))),
                "momentum_residual": mom, "solid_velocity_relative": float(np.mean(solid_v)),
                "pressure_gauge_offset": float(np.mean(gauge))}


TRACKS = {"heat_fourier": HeatFourier, "navier_stokes": NavierStokes,
          "gravity_potential": GravityPotential, "navier_stokes_obstacle": NavierStokesObstacle}


def get_track(name: str, **opts) -> Track:
    if name not in TRACKS:
        raise ValueError(f"unknown track {name!r}; known: {sorted(TRACKS)}")
    return TRACKS[name](**opts)
