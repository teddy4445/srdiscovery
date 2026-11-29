"""2-D incompressible flow past a cylinder on a staggered MAC grid (PhysLDM NS track).

Follows the paper's data-generation description: domain ``Lx x Ly = 4 x 1``, density 1,
``dt = 2e-3``, Poiseuille inflow with ``U_max ~ U(0.55, 0.90)``, cylinder at
``(0.5 Lx, 0.5)`` with radius ``U(0.075, 0.105)``, ``Re ~ U(80, 250)`` and
``nu = U_max (2 r) / Re``; no-slip walls and obstacle faces, zero-pressure outflow. Each
step: semi-Lagrangian advection (bilinear back-tracing on the staggered components) with
BFECC error compensation (``advection="semi_lagrangian"`` for the plain scheme),
explicit diffusion, and a pressure projection whose sparse Poisson matrix (Neumann at
walls, inflow and solid faces, Dirichlet at the outflow) is LU-factorised once per run.

Saved per frame: cell-centred ``u``, ``v`` (face averages), ``p`` (zero mean over fluid),
plus static ``fluid`` (1 in fluid cells) and ``sdf`` (signed distance to the cylinder).
CPU default grid 128 x 32 (square cells, dx = 1/32); the paper uses 128 x 128 cells on
the same domain. A spin-up of ``t_spinup`` (after an asymmetric velocity kick behind the
cylinder) lets the wake develop before frames are saved. Check at 128 x 32, U_max 0.8,
D 0.18: divergence ~1e-15 after projection; shedding Strouhal number (mean inflow velocity)
0.20 at Re 100 and 0.24 at Re 200 (confined-cylinder values; the unconfined values are
about 0.16 and 0.19).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from srbench.generators.field_tracks import _long
from srdiscovery.expressions.parse import parse
from srdiscovery.systems.generators import GeneratedData, register_generator


def _bilinear(f, x, y, x0, y0, dx, dy):
    """Sample array ``f[j, i]`` located at ``(x0 + i dx, y0 + j dy)``; clamped."""
    ny, nx = f.shape
    fi = np.clip((x - x0) / dx, 0, nx - 1)
    fj = np.clip((y - y0) / dy, 0, ny - 1)
    i0 = np.minimum(np.floor(fi).astype(int), nx - 2)
    j0 = np.minimum(np.floor(fj).astype(int), ny - 2)
    a, b = fi - i0, fj - j0
    return ((1 - a) * (1 - b) * f[j0, i0] + a * (1 - b) * f[j0, i0 + 1]
            + (1 - a) * b * f[j0 + 1, i0] + a * b * f[j0 + 1, i0 + 1])


class MACSolver:
    def __init__(self, nx, ny, Lx, Ly, radius, umax, nu, dt, center=None,
                 advection: str = "bfecc"):
        if advection not in ("semi_lagrangian", "bfecc"):
            raise ValueError("advection must be 'semi_lagrangian' or 'bfecc'")
        self.advection = advection
        self.nx, self.ny, self.Lx, self.Ly = nx, ny, Lx, Ly
        self.dx, self.dy = Lx / nx, Ly / ny
        self.umax, self.nu, self.dt = umax, nu, dt
        cx, cy = center if center is not None else (0.5 * Lx, 0.5 * Ly)
        xc = (np.arange(nx) + 0.5) * self.dx
        yc = (np.arange(ny) + 0.5) * self.dy
        X, Y = np.meshgrid(xc, yc)
        self.sdf = np.hypot(X - cx, Y - cy) - radius
        self.solid = self.sdf < 0
        self.fluid = ~self.solid
        # face masks: u faces (ny, nx+1), v faces (ny+1, nx) are open if both sides fluid
        su = np.ones((ny, nx + 1), bool)
        su[:, 1:-1] = self.fluid[:, 1:] & self.fluid[:, :-1]
        sv = np.zeros((ny + 1, nx), bool)
        sv[1:-1, :] = self.fluid[1:, :] & self.fluid[:-1, :]
        self.u_open, self.v_open = su, sv
        yf = (np.arange(ny) + 0.5) * self.dy
        self.inflow = 4 * umax * yf * (Ly - yf) / Ly ** 2
        self.u = np.zeros((ny, nx + 1))
        self.u[:, :] = self.inflow[:, None]
        self.u[~su] = 0.0
        self.v = np.zeros((ny + 1, nx))
        self._build_poisson()

    def _build_poisson(self):
        nx, ny, dx, dy = self.nx, self.ny, self.dx, self.dy
        idx = -np.ones((ny, nx), int)
        cells = np.argwhere(self.fluid)
        idx[self.fluid] = np.arange(len(cells))
        rows, cols, vals = [], [], []
        for k, (j, i) in enumerate(cells):
            diag = 0.0
            for dj, di, h in ((0, 1, dx), (0, -1, dx), (1, 0, dy), (-1, 0, dy)):
                jj, ii = j + dj, i + di
                if ii >= nx:  # outflow: Dirichlet p = 0 via ghost
                    diag -= 1 / h ** 2
                    continue
                if ii < 0 or jj < 0 or jj >= ny or not self.fluid[jj, ii]:
                    continue  # Neumann (inflow, walls, solid faces)
                rows.append(k)
                cols.append(idx[jj, ii])
                vals.append(1 / h ** 2)
                diag -= 1 / h ** 2
            rows.append(k)
            cols.append(k)
            vals.append(diag)
        A = sparse.csc_matrix((vals, (rows, cols)), shape=(len(cells), len(cells)))
        self._lu = splu(A)
        self._idx = idx

    def _bc(self):
        self.u[:, 0] = self.inflow
        self.u[:, -1] = self.u[:, -2]  # zero-gradient outflow
        self.u[~self.u_open] = 0.0
        self.v[0, :] = self.v[-1, :] = 0.0
        self.v[:, 0] = 0.0
        self.v[~self.v_open] = 0.0

    def _advect(self):
        if self.advection == "bfecc":
            u0, v0 = self.u.copy(), self.v.copy()
            self._vel = (u0, v0)              # all three passes use the step's velocity
            self._advect_once(+1)             # forward
            self._advect_once(-1)             # backward
            eu, ev = 0.5 * (u0 - self.u), 0.5 * (v0 - self.v)
            self.u, self.v = u0 + eu, v0 + ev
            self._advect_once(+1)             # forward from the corrected field
            self._vel = None
        else:
            self._advect_once(+1)

    def _advect_once(self, sign):
        dx, dy, dt = self.dx, self.dy, sign * self.dt
        nx, ny = self.nx, self.ny
        # u-face positions and velocities there
        xu = np.arange(nx + 1) * dx
        yu = (np.arange(ny) + 0.5) * dy
        XU, YU = np.meshgrid(xu, yu)
        xv = (np.arange(nx) + 0.5) * dx
        yv = np.arange(ny + 1) * dy
        XV, YV = np.meshgrid(xv, yv)
        ua, va = self._vel if getattr(self, "_vel", None) is not None else (self.u, self.v)
        vu = _bilinear(va, XU, YU, 0.5 * dx, 0.0, dx, dy)
        uv = _bilinear(ua, XV, YV, 0.0, 0.5 * dy, dx, dy)
        u_new = _bilinear(self.u, XU - dt * ua, YU - dt * vu, 0.0, 0.5 * dy, dx, dy)
        v_new = _bilinear(self.v, XV - dt * uv, YV - dt * va, 0.5 * dx, 0.0, dx, dy)
        self.u, self.v = u_new, v_new

    @staticmethod
    def _lap(f, dx, dy):
        p = np.pad(f, 1, mode="edge")
        return ((p[1:-1, 2:] - 2 * f + p[1:-1, :-2]) / dx ** 2
                + (p[2:, 1:-1] - 2 * f + p[:-2, 1:-1]) / dy ** 2)

    def _diffuse(self):
        self.u = self.u + self.dt * self.nu * self._lap(self.u, self.dx, self.dy)
        self.v = self.v + self.dt * self.nu * self._lap(self.v, self.dx, self.dy)

    def divergence(self):
        return ((self.u[:, 1:] - self.u[:, :-1]) / self.dx
                + (self.v[1:, :] - self.v[:-1, :]) / self.dy)

    def _project(self):
        div = self.divergence()
        rhs = div[self.fluid] / self.dt
        p_f = self._lu.solve(rhs)
        p = np.zeros((self.ny, self.nx))
        p[self.fluid] = p_f
        gx = np.zeros_like(self.u)
        gx[:, 1:-1] = (p[:, 1:] - p[:, :-1]) / self.dx
        gx[:, -1] = (0.0 - p[:, -1]) / self.dx  # ghost p = 0 beyond the outflow face
        gy = np.zeros_like(self.v)
        gy[1:-1, :] = (p[1:, :] - p[:-1, :]) / self.dy
        open_u = self.u_open.copy()
        open_u[:, 0] = False  # inflow prescribed
        self.u -= self.dt * gx * open_u
        self.v[1:-1, :] -= self.dt * gy[1:-1, :] * self.v_open[1:-1, :]
        self.p = p

    def step(self):
        self._advect()
        self._diffuse()
        self._bc()
        self._project()

    def cell_fields(self):
        uc = 0.5 * (self.u[:, 1:] + self.u[:, :-1])
        vc = 0.5 * (self.v[1:, :] + self.v[:-1, :])
        p = self.p.copy()
        p[self.fluid] -= p[self.fluid].mean()
        p[self.solid] = 0.0
        uc[self.solid] = vc[self.solid] = 0.0
        return uc, vc, p


@register_generator("navier_stokes_obstacle_2d")
def navier_stokes_obstacle_2d(*, seed: int, noise: float = 0.0, n_runs: int = 8,
                              nx: int = 128, ny: int = 32, nt: int = 32,
                              t_save: float = 0.1, t_spinup: float = 8.0, dt: float = 2e-3,
                              dataset_id: str = "navier_stokes_obstacle_2d") -> GeneratedData:
    rng = np.random.default_rng(seed)
    Lx, Ly = 4.0, 1.0
    stride = int(round(t_save / dt))
    fields, times, scal = [], [], []
    for _ in range(n_runs):
        umax, radius, Re = rng.uniform(0.55, 0.90), rng.uniform(0.075, 0.105), \
            rng.uniform(80, 250)
        nu = umax * 2 * radius / Re
        S = MACSolver(nx, ny, Lx, Ly, radius, umax, nu, dt)
        # asymmetric kick behind the cylinder (random sign) triggers vortex shedding
        xv = (np.arange(nx) + 0.5) * Lx / nx
        yv = np.arange(ny + 1) * Ly / ny
        XV, YV = np.meshgrid(xv, yv)
        S.v += (rng.choice([-1, 1]) * 0.1 * umax * np.exp(
            -((XV - 0.5 * Lx - 3 * radius) ** 2 + (YV - 0.5 * Ly) ** 2) / (0.1 * Ly) ** 2)
            * S.v_open)
        for _ in range(int(round(t_spinup / dt))):
            S.step()
        us, vs, ps = [], [], []
        for k in range(nt * stride):
            if k % stride == 0:
                u, v, p = S.cell_fields()
                us.append(u.T)
                vs.append(v.T)
                ps.append(p.T)
            S.step()
        F = {"u": np.array(us), "v": np.array(vs), "p": np.array(ps)}
        F["fluid"] = np.broadcast_to(S.fluid.T.astype(float), F["u"].shape)
        F["sdf"] = np.broadcast_to(S.sdf.T, F["u"].shape)
        fields.append(F)
        times.append(t_save * np.arange(nt))
        scal.append({"nu": nu, "Re": Re, "U": umax, "radius": radius,
                     "max_divergence": float(np.abs(S.divergence()[S.fluid]).max())})
    xg = (np.arange(nx) + 0.5) * Lx / nx
    yg = (np.arange(ny) + 0.5) * Ly / ny
    obs = _long(dataset_id, fields, times, (xg, yg), scal, {"u": "m/s", "v": "m/s", "p": "Pa"},
                seed, noise, rng, ("u", "v", "p"))
    return GeneratedData(obs, {"v_t": parse("-(adv_x) - adv_y - p_y + nu * lap_v")},
                         "incompressible flow past a cylinder (MAC projection solver)",
                         {"track": "navier_stokes_obstacle", "dx": Lx / nx, "dy": Ly / ny,
                          "nx": nx, "ny": ny})
