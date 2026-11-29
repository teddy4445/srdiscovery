"""Field generators for the PhysLDM paper's three physical tracks (CPU sizes).

* ``heat_fourier_2d`` - heat conduction with a heterogeneous piecewise-constant
  conductivity (2 x 2 patches, base U(5, 50), clipped to [5, 50]), uniform initial
  temperature U(0, 50), insulated (zero-flux) walls and a constant disk source (radius and
  power scaled from the paper's 30-50 cells / 500-1000 on 128 cells); explicit finite
  differences with ``dt = 0.8 dx^2 / (8 k_max)``; stores T and cell-centred heat fluxes
  (mean of the face fluxes ``-k_face dT/dn``, harmonic face conductivity). SR target:
  Fourier's law ``q_x = -k dT/dx``.
* ``navier_stokes_2d`` - incompressible 2-D Navier-Stokes. **Deviation:** a periodic box
  integrated pseudo-spectrally in vorticity form (no obstacle, no MAC grid); ``Re`` is
  sampled from [80, 250] and ``nu = U L / Re``. Stores ``u``, ``v`` and the pressure from
  the pressure Poisson equation. SR target: ``v_t = -u v_x - v v_y - p_y + nu lap(v)``.
* ``moving_mass_potential`` - ``Phi = -G m / sqrt((x - xm)^2 + (y - ym)^2 + eps^2)``,
  ``G = 1``, a source moving at constant velocity inside a margin (mass U(20, 80);
  softening, speed and margin scaled from the paper's 128-cell values). SR target: the
  inverse-scaled potential ``-G m / Phi = sqrt(dx^2 + dy^2 + eps^2)``.

All three return long-format observations (run, t, x, y) with per-run scalar columns.
"""

from __future__ import annotations

import numpy as np

from srdiscovery.data.schema import ObservationSet, VariableSpec
from srdiscovery.expressions.parse import parse
from srdiscovery.systems.generators import GeneratedData, register_generator


def _long(name, fields: list[dict], t_list, grid, scalars: list[dict], units, seed, noise,
          rng, noisy):
    rows: dict = {"t": [], "x": [], "y": []}
    gids, sids = [], []
    keys = list(fields[0])
    skeys = list(scalars[0]) if scalars else []
    for k in keys + skeys:
        rows[k] = []
    for r, (F, t) in enumerate(zip(fields, t_list)):
        T, X, Y = np.meshgrid(t, grid[0], grid[1], indexing="ij")
        rows["t"].append(T.ravel())
        rows["x"].append(X.ravel())
        rows["y"].append(Y.ravel())
        for k in keys:
            rows[k].append(np.asarray(F[k]).ravel())
        for k in skeys:
            rows[k].append(np.full(T.size, scalars[r][k]))
        gids += [f"r{r:03d}"] * T.size
        sids += [f"r{r:03d}_{i:06d}" for i in range(T.size)]
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    if noise > 0:
        for k in noisy:
            cols[k] = cols[k] + rng.normal(0, noise * np.std(cols[k]), cols[k].size)
    roles = {"t": "time", "x": "coordinate", "y": "coordinate"}
    return ObservationSet([VariableSpec(k, roles.get(k, "state" if k in keys else "input"),
                                        units=units.get(k, "unknown")) for k in cols],
                          cols, np.array(sids), group_ids=np.array(gids), layout="trajectory",
                          time="t", dataset_id=name, version=f"seed{seed}-noise{noise:g}")


def _harmonic(a, b):
    return 2 * a * b / (a + b)


@register_generator("heat_fourier_2d")
def heat_fourier_2d(*, seed: int, noise: float = 0.0, n_runs: int = 12, n: int = 24,
                    nt: int = 16, save_every: int = 32,
                    dataset_id: str = "heat_fourier_2d") -> GeneratedData:
    rng = np.random.default_rng(seed)
    dx = 1.0
    kmax = 50.0
    dt = 0.8 * dx ** 2 / (8 * kmax)
    s = n / 128
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    fields, scal, times = [], [], []
    for _ in range(n_runs):
        base = rng.uniform(5, 50)
        fac = rng.uniform(0.5, 1.5, (2, 2))
        k = np.clip(base * np.kron(fac, np.ones((n // 2, n // 2))), 5, 50)
        rad = rng.uniform(30, 50) * s
        cx, cy = rng.uniform(rad, n - rad, 2) if n - rad > rad else (n / 2, n / 2)
        disk = ((ii - cx) ** 2 + (jj - cy) ** 2 <= rad ** 2).astype(float)
        power = rng.uniform(500, 1000) * s ** 2
        src = power * disk / max(disk.sum(), 1.0)
        T = np.full((n, n), rng.uniform(0, 50))
        kx = _harmonic(k[1:, :], k[:-1, :])  # faces between i and i+1
        ky = _harmonic(k[:, 1:], k[:, :-1])
        Ts, qxs, qys = [], [], []
        for step in range(nt * save_every):
            fx = -kx * (T[1:, :] - T[:-1, :]) / dx
            fy = -ky * (T[:, 1:] - T[:, :-1]) / dx
            if step % save_every == 0:
                qx = np.zeros((n, n))
                qy = np.zeros((n, n))
                qx[:-1] += fx / 2
                qx[1:] += fx / 2
                qy[:, :-1] += fy / 2
                qy[:, 1:] += fy / 2
                Ts.append(T.copy())
                qxs.append(qx)
                qys.append(qy)
            div = np.zeros((n, n))
            div[:-1] += fx
            div[1:] -= fx
            div[:, :-1] += fy
            div[:, 1:] -= fy
            T = T + dt * (src - div / dx)
        t = dt * save_every * np.arange(nt)
        fields.append({"T": np.array(Ts), "qx": np.array(qxs), "qy": np.array(qys),
                       "k": np.broadcast_to(k, (nt, n, n)), "src": np.broadcast_to(src, (nt, n, n))})
        times.append(t)
        scal.append({"power": power, "radius": rad})
    grid = (np.arange(n) * dx, np.arange(n) * dx)
    obs = _long(dataset_id, fields, times, grid, scal,
                {"T": "K", "qx": "W/m^2", "qy": "W/m^2", "k": "W/(m K)"}, seed, noise, rng,
                ("T", "qx", "qy"))
    return GeneratedData(obs, {"qx": parse("-(k * dTdx)"), "qy": parse("-(k * dTdy)")},
                         "Fourier's law (explicit finite-volume heat solver; PhysLDM heat track)",
                         {"track": "heat_fourier", "dx": dx, "n": n, "dt_saved": dt * save_every})


def _spectral(n, L):
    k = 2 * np.pi * np.fft.fftfreq(n, d=L / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2i = np.where(K2 == 0, 0.0, 1.0 / np.where(K2 == 0, 1.0, K2))
    return KX, KY, K2, K2i


def ns_fields_from_vorticity(w, KX, KY, K2i):
    wh = np.fft.fft2(w)
    psih = wh * K2i
    u = np.real(np.fft.ifft2(1j * KY * psih))
    v = np.real(np.fft.ifft2(-1j * KX * psih))
    uh, vh = np.fft.fft2(u), np.fft.fft2(v)
    ux, uy = np.real(np.fft.ifft2(1j * KX * uh)), np.real(np.fft.ifft2(1j * KY * uh))
    vx, vy = np.real(np.fft.ifft2(1j * KX * vh)), np.real(np.fft.ifft2(1j * KY * vh))
    rhs = -(ux ** 2 + 2 * uy * vx + vy ** 2)
    p = np.real(np.fft.ifft2(-np.fft.fft2(rhs) * K2i))
    return u, v, p


@register_generator("navier_stokes_2d")
def navier_stokes_2d(*, seed: int, noise: float = 0.0, n_runs: int = 12, n: int = 32,
                     nt: int = 16, t_save: float = 0.05, dt: float = 0.005,
                     dataset_id: str = "navier_stokes_2d") -> GeneratedData:
    rng = np.random.default_rng(seed)
    L = 2 * np.pi
    KX, KY, K2, K2i = _spectral(n, L)
    dealias = (np.abs(KX) < (2 / 3) * np.abs(KX).max()) & (np.abs(KY) < (2 / 3) * np.abs(KY).max())
    stride = int(round(t_save / dt))
    fields, times, scal = [], [], []
    g = np.arange(n) * L / n
    X, Y = np.meshgrid(g, g, indexing="ij")
    for _ in range(n_runs):
        w = np.zeros((n, n))
        for _m in range(4):
            a, b = rng.integers(1, 4, 2)
            w += rng.normal() * np.cos(a * X + rng.uniform(0, 2 * np.pi)) * np.cos(
                b * Y + rng.uniform(0, 2 * np.pi))
        u0, v0, _ = ns_fields_from_vorticity(w, KX, KY, K2i)
        U = float(np.max(np.hypot(u0, v0)))
        target_u = rng.uniform(0.55, 0.90)
        w *= target_u / U
        Re = rng.uniform(80, 250)
        nu = target_u * 1.0 / Re  # length scale 1 (forcing-free decaying turbulence)
        wh = np.fft.fft2(w)

        def rhs(wh, nu=nu):
            psih = wh * K2i
            u = np.real(np.fft.ifft2(1j * KY * psih))
            v = np.real(np.fft.ifft2(-1j * KX * psih))
            wx = np.real(np.fft.ifft2(1j * KX * wh))
            wy = np.real(np.fft.ifft2(1j * KY * wh))
            return -np.fft.fft2(u * wx + v * wy) * dealias - nu * K2 * wh

        us, vs, ps = [], [], []
        for step in range(nt * stride):
            if step % stride == 0:
                u, v, p = ns_fields_from_vorticity(np.real(np.fft.ifft2(wh)), KX, KY, K2i)
                us.append(u)
                vs.append(v)
                ps.append(p)
            k1 = rhs(wh)
            k2 = rhs(wh + dt / 2 * k1)
            k3 = rhs(wh + dt / 2 * k2)
            k4 = rhs(wh + dt * k3)
            wh = wh + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        fields.append({"u": np.array(us), "v": np.array(vs), "p": np.array(ps)})
        times.append(t_save * np.arange(nt))
        scal.append({"nu": nu, "Re": Re, "U": target_u})
    obs = _long(dataset_id, fields, times, (g, g), scal, {"u": "m/s", "v": "m/s", "p": "Pa"},
                seed, noise, rng, ("u", "v", "p"))
    return GeneratedData(obs, {"v_t": parse("-(adv_x) - adv_y - p_y + nu * lap_v")},
                         "incompressible Navier-Stokes v-momentum (periodic pseudo-spectral "
                         "solver; deviation from the paper's obstacle flow)",
                         {"track": "navier_stokes", "dx": L / n, "n": n, "periodic": True})


@register_generator("moving_mass_potential")
def moving_mass_potential(*, seed: int, noise: float = 0.0, n_runs: int = 12, n: int = 32,
                          nt: int = 16, dataset_id: str = "moving_mass_potential"
                          ) -> GeneratedData:
    rng = np.random.default_rng(seed)
    s = n / 128
    margin = 10 * s
    g = np.arange(n, dtype=float)
    X, Y = np.meshgrid(g, g, indexing="ij")
    fields, times, scal = [], [], []
    for _ in range(n_runs):
        m, eps = rng.uniform(20, 80), rng.uniform(3.5, 7.0) * s
        dts = rng.uniform(0.9, 1.1)
        T = dts * (nt - 1)
        lo, hi = margin, n - 1 - margin
        while True:
            ang = rng.uniform(0, 2 * np.pi)
            speed = rng.uniform(2.5, 4.5) * s
            vx, vy = speed * np.cos(ang), speed * np.sin(ang)
            x0 = rng.uniform(max(lo, lo - vx * T), min(hi, hi - vx * T)) if \
                max(lo, lo - vx * T) < min(hi, hi - vx * T) else None
            y0 = rng.uniform(max(lo, lo - vy * T), min(hi, hi - vy * T)) if \
                max(lo, lo - vy * T) < min(hi, hi - vy * T) else None
            if x0 is not None and y0 is not None:
                break
        t = dts * np.arange(nt)
        xm, ym = x0 + vx * t, y0 + vy * t
        t = np.arange(nt, dtype=float)  # frame index (shared grid); dt_saved is a scalar
        phi = -m / np.sqrt((X[None] - xm[:, None, None]) ** 2
                           + (Y[None] - ym[:, None, None]) ** 2 + eps ** 2)
        fields.append({"phi": phi, "xm": np.broadcast_to(xm[:, None, None], phi.shape),
                       "ym": np.broadcast_to(ym[:, None, None], phi.shape)})
        times.append(t)
        scal.append({"m": m, "eps": eps, "vx": vx * dts, "vy": vy * dts, "dt_saved": dts})
    obs = _long(dataset_id, fields, times, (g, g), scal, {"phi": "1"}, seed, noise, rng,
                ("phi",))
    return GeneratedData(obs, {"r_soft": parse("sqrt(dx * dx + dy * dy + eps * eps)")},
                         "softened Newtonian potential of a moving mass (G = 1)",
                         {"track": "gravity_potential", "dx": 1.0, "n": n})
