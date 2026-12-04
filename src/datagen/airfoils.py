#!/usr/bin/env python3
"""
airfoils.py - the 400 airfoils of the study (4 batches of 100), their splits, and the 2D geometry helpers.

Shapes: NACA 4-digit sections (chord 1, leading edge at the origin, closed trailing edge, 200-point
cosine-spaced outline), set by
    m  max camber        0 - 6 %
    p  camber position   0.2 - 0.6
    t  thickness         6 - 18 %
The 400 (m, p, t) triples are a sliced Latin hypercube over that box (fixed seed):
    batch 0  afl_000 - afl_099      each batch on its own is a 100-point Latin hypercube, and the
    batch 1  afl_100 - afl_199      400 together are a 400-point Latin hypercube, so the CFD can run
    batch 2  afl_200 - afl_299      one batch at a time and every added batch fills in the box
    batch 3  afl_300 - afl_399      between the airfoils already simulated
The pool is fixed: adding batches never changes the airfoils of earlier batches.
A triple whose outline fails the validity checks is redrawn inside the same hypercube cell.
The airfoil is NOT rotated: the angle of attack is set by the free-stream direction in the CFD.

Shape code: (m, p, t) normalized to [0, 1] over the box - the network's shape input.

Split (by airfoil, inside every batch): 60 train / 20 val / 20 test, stratified on 3 x 3 bins (thickness
tertile x camber tertile) so every split covers the same range. Batches 0-3 together: 240 / 80 / 80.
Batches 1-3 can instead be run in random-Re mode (Airfoil.set_random_re): split "none" and N_RANDOM_RE
random Reynolds numbers in [RE_RANDOM_MIN, RE_RANDOM_MAX] per airfoil (random_reynolds).

Usage
    python airfoils.py              # data/airfoils.json, data/airfoils.csv, data/airfoils.png
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import config as C

BOX = np.array([C.CAMBER, C.CAMBER_POS, C.THICKNESS])          # (3, 2): lower, upper per parameter


# ======================================================================================
# NACA 4-digit sections
# ======================================================================================


def naca4(m, p, t, n=C.OUTLINE_POINTS):
    """Closed-trailing-edge NACA 4-digit outline, chord 1, leading edge at the origin, counter-clockwise
    (trailing edge -> upper surface -> leading edge -> lower surface); 2n - 2 points."""
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))                        # cosine spacing: dense at both edges
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m <= 0:
        yc = dyc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.r_[np.c_[xu, yu][::-1], np.c_[xl, yl][1:-1]]


def naca_code(m, p, t):
    return f"NACA{round(m * 100)}{round(p * 10) if round(m * 100) > 0 else 0}{round(t * 100):02d}"


@dataclass
class Airfoil:
    name: str
    index: int
    batch: int         # simulation batch: index // BATCH_SIZE
    split: str         # "train", "val" or "test"
    code: str          # NACA designation (rounded; the exact m, p, t are below)
    m: float
    p: float
    t: float
    shape_code: tuple  # (m, p, t) normalized to [0, 1]
    lhs_cell: tuple    # Latin hypercube cell of each parameter
    redraws: int       # how many times the triple was redrawn
    re_mode: str = "split"   # "split": fixed Re by split; "random": random Re, no split (batches 1-3, opt-in)
    n_re: int = 0            # random mode: Reynolds numbers per airfoil

    def outline(self):
        return naca4(self.m, self.p, self.t)

    def reynolds(self):
        """The Reynolds numbers this airfoil is simulated at, ascending."""
        if self.re_mode == "random":
            return random_reynolds(self.index, self.n_re)
        return tuple(C.RE_BY_SPLIT[self.split])

    def set_random_re(self, n_re=C.N_RANDOM_RE):
        if self.batch not in C.RANDOM_RE_BATCHES:
            raise SystemExit(f"{self.name}: random Re is only for batches {list(C.RANDOM_RE_BATCHES)}")
        self.re_mode, self.n_re, self.split = "random", n_re, "none"

    def to_dict(self):
        return asdict(self)


def is_valid(P):
    """Thickness positive along the chord, no two non-adjacent edges cross, enough area to mesh."""
    A, B = P, np.roll(P, -1, 0)
    d = B - A
    r = A[None, :, :] - A[:, None, :]
    den = d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (r[..., 0] * d[None, :, 1] - r[..., 1] * d[None, :, 0]) / den
        u = (r[..., 0] * d[:, None, 1] - r[..., 1] * d[:, None, 0]) / den
    i, j = np.indices((len(P), len(P)))
    gap = np.abs(i - j)
    far = (gap > 1) & (gap < len(P) - 1)
    hit = far & (np.abs(den) > 1e-14) & (s > 0) & (s < 1) & (u > 0) & (u < 1)
    return (not hit.any()) and _thickness_positive(P) and polygon_area(P) > 0.02


def _thickness_positive(P):
    """Upper surface above the lower surface at every interior chord station."""
    n = (len(P) + 2) // 2
    up = P[:n][::-1]                      # leading edge -> trailing edge
    lo = np.r_[P[n - 1:n], P[n:], P[:1]]  # leading edge -> trailing edge
    xs = np.linspace(0.01, 0.99, 99)
    order = np.argsort(up[:, 0])
    yu = np.interp(xs, up[order, 0], up[order, 1])
    order = np.argsort(lo[:, 0])
    yl = np.interp(xs, lo[order, 0], lo[order, 1])
    return bool(np.all(yu - yl > 0))


def sliced_latin_hypercube(n_batches, batch_size, d, rng):
    """Cell index (N, d), N = n_batches x batch_size, of a sliced Latin hypercube: per dimension the N
    cells form batch_size groups of n_batches neighbouring cells, and every batch takes exactly one cell
    of every group. So each batch has one point per 1/batch_size stratum (a Latin hypercube on its own)
    and all N points have one point per 1/N stratum. Row b * batch_size + j is airfoil j of batch b."""
    N = n_batches * batch_size
    cells = np.empty((N, d), np.int64)
    for k in range(d):
        owner = np.array([rng.permutation(n_batches) for _ in range(batch_size)])  # owner[g, i]: batch of cell g*nb+i
        for b in range(n_batches):
            g = np.arange(batch_size)
            cell = g * n_batches + np.argmax(owner == b, axis=1)
            cells[b * batch_size:(b + 1) * batch_size, k] = cell[rng.permutation(batch_size)]
    return cells


_CACHE = {}


def all_airfoils(seed=C.SEED):
    """All N_AIRFOILS airfoils (every batch). Deterministic; computed once per process."""
    if seed in _CACHE:
        return list(_CACHE[seed])
    n = C.N_AIRFOILS
    rng = np.random.default_rng([seed, 1])
    cells = sliced_latin_hypercube(C.N_BATCHES, C.BATCH_SIZE, 3, rng)
    afs = []
    for k in range(n):
        for attempt in range(1000):
            u = (cells[k] + rng.random(3)) / n                     # point inside the sample's cell
            m, p, t = BOX[:, 0] + u * (BOX[:, 1] - BOX[:, 0])
            if is_valid(naca4(m, p, t)):
                break
        else:
            raise RuntimeError(f"no valid airfoil in LHS cell {cells[k]}")
        afs.append(Airfoil(f"afl_{k:03d}", k, k // C.BATCH_SIZE, "", naca_code(m, p, t), float(m), float(p),
                           float(t), tuple(float(v) for v in u), tuple(int(v) for v in cells[k]), attempt))
    for b in range(C.N_BATCHES):
        assign_splits([a for a in afs if a.batch == b], np.random.default_rng([seed, 2, b]))
    _CACHE[seed] = afs
    return list(afs)


def batch_airfoils(batches, seed=C.SEED):
    """The airfoils of the given batch numbers."""
    bad = sorted(set(batches) - set(range(C.N_BATCHES)))
    if bad:
        raise SystemExit(f"no batch {bad}: batches are 0 - {C.N_BATCHES - 1}")
    return [a for a in all_airfoils(seed) if a.batch in set(batches)]


def assign_splits(afs, rng):
    """60/20/20 by airfoil (within one batch), stratified on thickness tertile x camber tertile."""
    t = np.array([a.t for a in afs])
    m = np.array([a.m for a in afs])
    qt = np.quantile(t, np.linspace(0, 1, C.STRAT_BINS + 1)[1:-1])
    qm = np.quantile(m, np.linspace(0, 1, C.STRAT_BINS + 1)[1:-1])
    bt, bm = np.searchsorted(qt, t), np.searchsorted(qm, m)
    order = np.lexsort((rng.random(len(afs)), bm, bt))             # bin by bin, random inside a bin
    for k, i in enumerate(order):
        afs[i].split = C.SPLIT_PATTERN[k % len(C.SPLIT_PATTERN)]


def random_reynolds(index, n=C.N_RANDOM_RE, seed=C.SEED):
    """n random integer Re in [RE_RANDOM_MIN, RE_RANDOM_MAX], one per equal-width band (so they span the
    range), seeded by the airfoil index: the same airfoil always gets the same values."""
    rng = np.random.default_rng([seed, 3, index, n])
    edges = np.linspace(C.RE_RANDOM_MIN, C.RE_RANDOM_MAX, n + 1)
    re = np.round(edges[:-1] + rng.random(n) * np.diff(edges)).astype(int)
    return tuple(int(v) for v in np.unique(re))


def from_dict(d):
    d = dict(d)
    d["shape_code"], d["lhs_cell"] = tuple(d["shape_code"]), tuple(d["lhs_cell"])
    return Airfoil(**{k: d[k] for k in Airfoil.__dataclass_fields__})


# ======================================================================================
# 2D geometry helpers
# ======================================================================================


def polygon_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside(Q, P):
    """Point-in-polygon test (even-odd rule) for points Q (N, 2)."""
    Q = np.asarray(Q, float)
    x, y = Q[:, 0:1], Q[:, 1:2]
    ax, ay = P[:, 0], P[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    cross = (ay > y) != (by > y)
    xint = ax + (y - ay) * (bx - ax) / np.where(by == ay, 1e-300, by - ay)
    return (cross & (x < xint)).sum(1) % 2 == 1


def distance(Q, P, chunk=5000):
    """Distance from points Q (N, 2) to the outline P. Returns dist (N,)."""
    Q = np.asarray(Q, float)
    A, B = P, np.roll(P, -1, 0)
    AB = B - A
    L2 = np.maximum((AB**2).sum(1), 1e-300)
    dist = np.empty(len(Q))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk, None, :]
        tt = np.clip(((q - A) * AB).sum(-1) / L2, 0, 1)
        d2 = ((q - (A + tt[..., None] * AB)) ** 2).sum(-1)
        dist[s:s + chunk] = np.sqrt(d2.min(1))
    return dist


def signed_distance(Q, P):
    """Distance to the outline, negative inside the airfoil."""
    return np.where(inside(Q, P), -1.0, 1.0) * distance(Q, P)


def sample_outline(P, n, rng=None):
    """n points spaced evenly along the outline (random start), with outward unit normals."""
    rng = np.random.default_rng(rng)
    if polygon_area(P) < 0:
        P = P[::-1]
    A, B = P, np.roll(P, -1, 0)
    seg = np.hypot(*(B - A).T)
    cum = np.r_[0, np.cumsum(seg)]
    s = (rng.random() + np.arange(n)) / n * cum[-1]
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    f = ((s - cum[k]) / seg[k])[:, None]
    pts = A[k] + f * (B[k] - A[k])
    tan = (B[k] - A[k]) / seg[k][:, None]
    return pts, np.c_[tan[:, 1], -tan[:, 0]]          # counter-clockwise outline: normal = tangent x z


# ======================================================================================
# Output
# ======================================================================================


def save_list(airfoils, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    counts = {f"batch_{b}": {s: sum(a.split == s and a.batch == b for a in airfoils)
                             for s in ("train", "val", "test", "none") if any(a.split == s and a.batch == b for a in airfoils)}
              for b in sorted({a.batch for a in airfoils})}
    (folder / "airfoils.json").write_text(json.dumps(
        {"seed": C.SEED, "box": {"m": C.CAMBER, "p": C.CAMBER_POS, "t": C.THICKNESS},
         "batch_size": C.BATCH_SIZE, "n_batches": C.N_BATCHES, "counts": counts,
         "airfoils": [a.to_dict() for a in airfoils]}, indent=1))
    with open(folder / "airfoils.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "batch", "split", "re_mode", "reynolds", "naca", "m", "p", "t",
                    "m_norm", "p_norm", "t_norm"])
        for a in airfoils:
            w.writerow([a.name, a.batch, a.split, a.re_mode, " ".join(map(str, a.reynolds())), a.code,
                        f"{a.m:.6f}", f"{a.p:.6f}", f"{a.t:.6f}", *(f"{v:.6f}" for v in a.shape_code)])


def preview(airfoils, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colour = {"train": "tab:blue", "val": "tab:green", "test": "tab:orange", "none": "tab:gray"}
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(2, 2, 1)
    for b in sorted({a.batch for a in airfoils}):
        x = [a for a in airfoils if a.batch == b]
        ax.scatter([a.t for a in x], [a.m for a in x], s=12, label=f"batch {b}")
    ax.set_xlabel("thickness t")
    ax.set_ylabel("camber m")
    ax.legend(fontsize=7)
    ax.set_title(f"{len(airfoils)} airfoils by batch")
    ax = fig.add_subplot(2, 2, 2)
    for a in airfoils:
        ax.scatter(a.t, a.m, c=colour[a.split], s=12)
    ax.set_xlabel("thickness t")
    ax.set_title("by split (blue train, green val, orange test, grey random Re)")
    for i, a in enumerate(airfoils[:24]):
        ax2 = fig.add_subplot(6, 8, 25 + i)
        P = a.outline()
        ax2.fill(P[:, 0], P[:, 1], color=colour[a.split])
        ax2.set_xlim(-0.05, 1.05)
        ax2.set_ylim(-0.15, 0.2)
        ax2.set_aspect("equal")
        ax2.axis("off")
        ax2.set_title(f"{a.name} {a.code}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Generate the study's airfoil list and split.")
    ap.add_argument("--out", default="data", help="output folder")
    a = ap.parse_args()
    afs = all_airfoils()
    save_list(afs, a.out)
    preview(afs, Path(a.out) / "airfoils.png")
    n = {s: sum(x.split == s for x in afs) for s in ("train", "val", "test")}
    print(f"{len(afs)} airfoils in {C.N_BATCHES} batches of {C.BATCH_SIZE} {n} "
          f"-> {a.out}/airfoils.json, airfoils.csv, airfoils.png")


if __name__ == "__main__":
    main()
