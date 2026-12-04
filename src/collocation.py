"""Collocation sampling: interior (uniform + wall-refined + wake), soft boundaries, wall points,
and adaptive refinement (RAR: add highest-residual points; RAD: resample by residual)."""
from __future__ import annotations

import numpy as np

from src.geometry import distance_to_outline, inside_airfoil, sample_on_outline


def _in_domain(pts: np.ndarray, domain: dict) -> np.ndarray:
    return ((pts[:, 0] > domain["x_min"]) & (pts[:, 0] < domain["x_max"])
            & (pts[:, 1] > domain["y_min"]) & (pts[:, 1] < domain["y_max"]))


def _fluid(pts: np.ndarray, outline: np.ndarray, domain: dict) -> np.ndarray:
    pts = pts[_in_domain(pts, domain)]
    return pts[~inside_airfoil(pts, outline)]


def sample_uniform(outline: np.ndarray, domain: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    out, have = [], 0
    while have < n:
        c = np.stack([rng.uniform(domain["x_min"], domain["x_max"], 2 * n + 16),
                      rng.uniform(domain["y_min"], domain["y_max"], 2 * n + 16)], axis=1)
        c = _fluid(c, outline, domain)
        out.append(c)
        have += len(c)
    return np.concatenate(out)[:n]


def sample_wall_refined(outline: np.ndarray, domain: dict, n: int, scale: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Points with density falling off as exp(-d / scale) away from the surface."""
    out, have = [], 0
    while have < n:
        m = 4 * n + 64
        c = np.stack([rng.uniform(-1.0, 2.0, m), rng.uniform(-1.5, 1.5, m)], axis=1)
        c = _fluid(c, outline, domain)
        d = distance_to_outline(c, outline)
        c = c[rng.uniform(size=len(c)) < np.exp(-d / scale)]
        out.append(c)
        have += len(c)
    return np.concatenate(out)[:n]


def sample_wake(outline: np.ndarray, domain: dict, n: int, aoa_deg: float, spread: float,
                rng: np.random.Generator) -> np.ndarray:
    """Band behind the trailing edge along the free-stream direction, widening downstream."""
    te = outline[np.argmax(outline[:, 0])]
    out, have = [], 0
    a = np.deg2rad(aoa_deg)
    while have < n:
        m = 2 * n + 16
        s = rng.exponential(3.0, m)
        w = rng.normal(0.0, spread * (1.0 + 0.3 * s), m)
        c = np.stack([te[0] + s * np.cos(a) - w * np.sin(a), te[1] + s * np.sin(a) + w * np.cos(a)], axis=1)
        c = _fluid(c, outline, domain)
        out.append(c)
        have += len(c)
    return np.concatenate(out)[:n]


def sample_interior(outline: np.ndarray, domain: dict, n: int, ccfg: dict, aoa_deg: float,
                    rng: np.random.Generator) -> np.ndarray:
    n_wall = int(round(n * ccfg["frac_wall"]))
    n_wake = int(round(n * ccfg["frac_wake"]))
    n_uni = n - n_wall - n_wake
    parts = [sample_uniform(outline, domain, n_uni, rng)]
    if n_wall:
        parts.append(sample_wall_refined(outline, domain, n_wall, ccfg["wall_scale"], rng))
    if n_wake:
        parts.append(sample_wake(outline, domain, n_wake, aoa_deg, ccfg["wake_spread"], rng))
    return np.concatenate(parts).astype(np.float32)


def sample_boundaries(domain: dict, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Points on the four outer boundaries."""
    x0, x1, y0, y1 = domain["x_min"], domain["x_max"], domain["y_min"], domain["y_max"]
    ys = lambda: rng.uniform(y0, y1, n)
    xs = lambda: rng.uniform(x0, x1, n)
    return {
        "inlet": np.stack([np.full(n, x0), ys()], 1).astype(np.float32),
        "top": np.stack([xs(), np.full(n, y1)], 1).astype(np.float32),
        "bottom": np.stack([xs(), np.full(n, y0)], 1).astype(np.float32),
        "outlet": np.stack([np.full(n, x1), ys()], 1).astype(np.float32),
    }


def sample_wall(outline: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return sample_on_outline(outline, n, rng).astype(np.float32)


# ============================================================================ adaptive
def rar_select(pool: np.ndarray, residual: np.ndarray, n_add: int) -> np.ndarray:
    """Residual-adaptive refinement: the ``n_add`` pool points with the largest residual."""
    order = np.argsort(residual)[::-1]
    return pool[order[:n_add]]


def rad_resample(pool: np.ndarray, residual: np.ndarray, n: int, k: float, c: float,
                 rng: np.random.Generator) -> np.ndarray:
    """Residual-based adaptive distribution: p(x) ~ r^k / mean(r^k) + c."""
    w = residual**k
    w = w / max(w.mean(), 1e-30) + c
    w = w / w.sum()
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False, p=w)
    return pool[idx]
