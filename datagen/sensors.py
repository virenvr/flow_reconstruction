#!/usr/bin/env python3
"""
sensors.py - 25 velocity sensors per airfoil, one in each of 25 equal-area regions.

Layout (one per airfoil and layout seed, reused for all its angles and Re):
  1. A lattice of SENSOR_SAMPLES points covers the fluid (domain minus airfoil); each stands for an
     equal piece of area.
  2. 25 generator points are dropped at random in the fluid (no Lloyd smoothing: irregular shapes).
  3. Equal-area power diagram: each sample goes to the generator with the smallest |x - g_i|^2 - w_i;
     the weights are adjusted until every region holds 1/25 of the area within AREA_TOL.
  4. Every region must be one connected piece; otherwise the layout restarts with the next seed.
  5. One sensor per region, regions visited in random order, drawn from that region's samples that are
     at least CLEAR_OUT from the outer boundary and CLEAR_WALL from the airfoil; a draw closer than
     D_MIN to a sensor already placed is rejected and redrawn. MAX_REJECTS rejections in one region
     restart the layout with the next seed.
Layout 0 is the default; layouts 1-4 are the sensitivity layouts.

Readings: u and v only (never p), linearly interpolated from the cell centres (Delaunay), for every
converged run of the airfoil. Noise: Gaussian, sigma = level x std of that signal (u or v of that run)
over the 25 sensors, at 0 %, 1 % (default) and 5 %.

    load_sensors(path, alpha, Re, layout=0, noise=0.01)   read one case back

Usage (preview, no CFD needed)
    python sensors.py --airfoils afl_000 afl_050 --out data/sensor_layouts.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import config as C
from airfoils import distance, inside


def name_seed(name):
    """Deterministic integer seed from an airfoil name."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)


class Lattice:
    """Regular lattice over the domain; `fluid` marks the points outside the airfoil."""

    def __init__(self, P, n=C.SENSOR_SAMPLES, bounds=C.DOMAIN):
        (x0, x1), (y0, y1) = bounds
        W, H = x1 - x0, y1 - y0
        self.nx = int(round(np.sqrt(n * W / H)))
        self.ny = max(1, int(round(self.nx * H / W)))
        self.bounds = bounds
        gx = x0 + (np.arange(self.nx) + 0.5) * W / self.nx
        gy = y0 + (np.arange(self.ny) + 0.5) * H / self.ny
        xy = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)            # row-major: index = iy * nx + ix
        wall = np.full(len(xy), np.inf)
        near = (xy[:, 0] > P[:, 0].min() - 0.5) & (xy[:, 0] < P[:, 0].max() + 0.5) & \
               (xy[:, 1] > P[:, 1].min() - 0.5) & (xy[:, 1] < P[:, 1].max() + 0.5)
        k = np.flatnonzero(near)
        solid = np.zeros(len(xy), bool)
        solid[k] = inside(xy[k], P)
        wall[k] = distance(xy[k], P)
        self.fluid = ~solid
        self.xy = xy[self.fluid]
        self.d_wall = wall[self.fluid]
        self.d_out = np.minimum.reduce([self.xy[:, 0] - x0, x1 - self.xy[:, 0], self.xy[:, 1] - y0, y1 - self.xy[:, 1]])
        self.cell_area = W * H / (self.nx * self.ny)

    def image(self, labels):
        """Region label of every lattice point as an (ny, nx) int8 image, -1 inside the airfoil."""
        img = np.full(self.nx * self.ny, -1, np.int16)
        img[self.fluid] = labels
        return img.reshape(self.ny, self.nx).astype(np.int8)


def power_diagram(L, g, n_iter=60, tol=C.AREA_TOL):
    """Weights w so that every power cell of generators g holds 1/n of the fluid area within tol
    (damped Newton on the semi-discrete optimal-transport problem; boundary lengths between regions
    are counted on the lattice). Returns (w, labels) or (w, None) if it did not converge."""
    n = len(g)
    S32, g32 = L.xy.astype(np.float32), g.astype(np.float32)
    s2 = (S32 ** 2).sum(1)[:, None]
    g2 = (g32 ** 2).sum(1)[None, :]
    target = len(L.xy) / n
    (x0, x1), (y0, y1) = L.bounds
    dx, dy = (x1 - x0) / L.nx, (y1 - y0) / L.ny
    gap = np.hypot(*(g[:, None] - g[None]).transpose(2, 0, 1))
    np.fill_diagonal(gap, 1.0)

    def assign(w):
        return (s2 - 2 * S32 @ g32.T + g2 - w[None, :].astype(np.float32)).argmin(1)

    def error(lab):
        cnt = np.bincount(lab, minlength=n)
        return cnt, np.abs(cnt - target).max() / target

    w = np.zeros(n)
    lab = assign(w)
    cnt, err = error(lab)
    for _ in range(n_iter):
        if err <= tol:
            return w, lab
        img = L.image(lab).astype(np.int16)
        B = np.zeros((n, n))
        for a, b, length in ((img[:, :-1], img[:, 1:], dy), (img[:-1, :], img[1:, :], dx)):
            m = (a != b) & (a >= 0) & (b >= 0)
            np.add.at(B, (a[m], b[m]), length)
        B = B + B.T
        H = B / (2 * gap)                          # dA_i / dw_j = -H_ij (i != j)
        H = np.diag(H.sum(1)) - H
        rhs = (target - cnt) * L.cell_area
        H[0, :], H[:, 0], H[0, 0], rhs[0] = 0, 0, 1, 0  # weights are defined up to a constant: pin w_0
        try:
            step = np.linalg.solve(H + 1e-12 * np.eye(n), rhs)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.isfinite(step).all():
            break
        t = 1.0
        while t > 1e-4:                            # damping: accept the first step that lowers the error
            lab_t = assign(w + t * step)
            cnt_t, err_t = error(lab_t)
            if err_t < err and cnt_t.min() > 0:
                w, lab, cnt, err = w + t * step, lab_t, cnt_t, err_t
                break
            t *= 0.5
        else:
            break
    return w, (lab if err <= tol else None)


def connected(L, labels, n):
    """Every region one connected piece (4-connectivity on the lattice)."""
    from scipy.ndimage import label
    img = L.image(labels)
    return all(label(img == k)[1] == 1 for k in range(n))


def make_layout(name, P, layout=0, L=None, n=C.N_SENSORS, d_min=C.D_MIN, clear_out=C.CLEAR_OUT,
                clear_wall=C.CLEAR_WALL, max_rejects=C.MAX_REJECTS, max_attempts=50):
    """One sensor layout. Returns a dict: positions (n, 2), region of each sensor, generators, weights,
    region image, the seed used and the attempt count."""
    L = Lattice(P) if L is None else L
    for attempt in range(max_attempts):
        seed = [C.SEED, name_seed(name), layout, attempt]
        rng = np.random.default_rng(seed)
        g = L.xy[rng.choice(len(L.xy), n, replace=False)]
        w, lab = power_diagram(L, g)
        if lab is None or not connected(L, lab, n):
            continue
        ok = (L.d_out >= clear_out) & (L.d_wall >= clear_wall)
        pos, region = [], []
        for k in rng.permutation(n):
            cand = np.flatnonzero((lab == k) & ok)
            placed = False
            for _ in range(max_rejects if len(cand) else 0):
                x = L.xy[cand[rng.integers(len(cand))]]
                if not pos or np.hypot(*(np.array(pos) - x).T).min() >= d_min:
                    pos.append(x)
                    region.append(k)
                    placed = True
                    break
            if not placed:
                break
        if len(pos) < n:
            continue
        area = np.bincount(lab, minlength=n) * L.cell_area
        return {"positions": np.array(pos), "region": np.array(region), "generators": g, "weights": w,
                "regions_image": L.image(lab), "region_area": area, "seed": seed, "attempt": attempt}
    raise RuntimeError(f"{name}: no valid sensor layout {layout} in {max_attempts} attempts")


# ======================================================================================
# Readings
# ======================================================================================


def add_noise(clean, level, rng):
    """clean (R, n): one row per run. sigma = level x std of that row (the signal over the sensors)."""
    if not level:
        return clean.astype(np.float32), np.zeros(len(clean))
    sigma = level * clean.std(1)
    return (clean + sigma[:, None] * rng.standard_normal(clean.shape)).astype(np.float32), sigma


def readings(xy, runs, positions):
    """Velocity at the sensor positions for every run: (R, n) arrays u, v.
    runs: list of (u (N,), v (N,)) on the cell centres xy."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.spatial import Delaunay
    tri = Delaunay(xy)
    U, V = [], []
    for u, v in runs:
        vals = np.c_[u, v]
        r = LinearNDInterpolator(tri, vals)(positions)
        bad = ~np.isfinite(r).all(1)
        if bad.any():
            r[bad] = NearestNDInterpolator(xy, vals)(positions[bad])
        U.append(r[:, 0])
        V.append(r[:, 1])
    return np.array(U), np.array(V)


def save_sensors(out, name, layouts, run_keys, xy, fields, noise_levels):
    """layouts: list of make_layout dicts; run_keys: list of (alpha, Re); fields: list of (u, v)."""
    data = {"alpha": np.array([k[0] for k in run_keys], float), "Re": np.array([k[1] for k in run_keys], float),
            "noise_levels": np.array(noise_levels, float)}
    meta = {"airfoil": name, "n_sensors": C.N_SENSORS, "d_min": C.D_MIN, "clear_out": C.CLEAR_OUT,
            "clear_wall": C.CLEAR_WALL, "area_tol": C.AREA_TOL, "domain": C.DOMAIN,
            "noise": "sigma = level x std of that run's u (or v) over the sensors",
            "regions_image": "region label per lattice point, -1 inside the airfoil; lattice spans the domain",
            "layouts": []}
    for k, lay in enumerate(layouts):
        u, v = readings(xy, fields, lay["positions"])
        data.update({f"pos_L{k}": lay["positions"], f"gen_L{k}": lay["generators"], f"w_L{k}": lay["weights"],
                     f"region_L{k}": lay["region"], f"regions_image_L{k}": lay["regions_image"],
                     f"u_L{k}": u.astype(np.float32), f"v_L{k}": v.astype(np.float32)})
        for i, lvl in enumerate(noise_levels):
            if not lvl:
                continue
            rng = np.random.default_rng([C.SEED, name_seed(name), k, 7, i])
            data[f"u_L{k}_n{lvl:.2f}"], su = add_noise(u, lvl, rng)
            data[f"v_L{k}_n{lvl:.2f}"], sv = add_noise(v, lvl, rng)
            data[f"sigma_L{k}_n{lvl:.2f}"] = np.c_[su, sv]
        meta["layouts"].append({"layout": k, "seed": lay["seed"], "attempt": lay["attempt"],
                                "region_area_min": float(lay["region_area"].min()),
                                "region_area_max": float(lay["region_area"].max())})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=json.dumps(meta), **data)


def load_sensors(path, alpha, Re, layout=0, noise=C.DEFAULT_NOISE):
    """One case: positions (25, 2), u v (25,) at the noise level, and the clean u_clean v_clean."""
    s = np.load(path)
    hit = np.flatnonzero((s["alpha"] == alpha) & (s["Re"] == Re))
    if not len(hit):
        raise ValueError(f"{Path(path).name}: no run at alpha {alpha}, Re {Re}")
    r = hit[0]
    key = f"_n{noise:.2f}" if noise else ""
    if noise and f"u_L{layout}{key}" not in s.files:
        raise ValueError(f"{Path(path).name}: noise level {noise} not stored")
    return {"positions": s[f"pos_L{layout}"], "u": s[f"u_L{layout}{key}"][r], "v": s[f"v_L{layout}{key}"][r],
            "u_clean": s[f"u_L{layout}"][r], "v_clean": s[f"v_L{layout}"][r]}


# ======================================================================================
# Preview
# ======================================================================================


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from airfoils import all_airfoils
    ap = argparse.ArgumentParser(description="Preview the sensor layouts (no CFD needed).")
    ap.add_argument("--airfoils", nargs="+", default=["afl_000", "afl_050"])
    ap.add_argument("--layouts", type=int, default=2)
    ap.add_argument("--samples", type=int, default=C.SENSOR_SAMPLES)
    ap.add_argument("--out", default="data/sensor_layouts.png")
    a = ap.parse_args()
    afs = {x.name: x for x in all_airfoils()}
    fig, axes = plt.subplots(len(a.airfoils), a.layouts, figsize=(6 * a.layouts, 3.9 * len(a.airfoils)),
                             squeeze=False)
    (x0, x1), (y0, y1) = C.DOMAIN
    for i, name in enumerate(a.airfoils):
        P = afs[name].outline()
        L = Lattice(P, a.samples)
        for k in range(a.layouts):
            lay = make_layout(name, P, k, L)
            ax = axes[i, k]
            img = np.ma.masked_less(lay["regions_image"], 0)
            ax.imshow(img % 10, extent=(x0, x1, y0, y1), origin="lower", cmap="tab10", vmin=0, vmax=9,
                      alpha=0.35, interpolation="nearest")
            ax.fill(P[:, 0], P[:, 1], color="0.1")
            ax.plot(*lay["positions"].T, "o", ms=4, mfc="w", mec="k")
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ar = lay["region_area"]
            ax.set_title(f"{name} {afs[name].code}, layout {k}: area {ar.min():.2f}-{ar.max():.2f} "
                         f"(attempt {lay['attempt']})", fontsize=8)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"sensor layouts -> {a.out}")


if __name__ == "__main__":
    main()
