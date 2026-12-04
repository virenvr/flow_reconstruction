"""Geometry for the PINN side. Airfoil shapes, inside tests and NumPy distances come from the generator
(``datagen/airfoils.py`` via ``src.cfd``); this module adds what training needs on top: a
differentiable distance function in torch, the wall function phi(d), surface panels for forces, and
the choice of representative airfoils for the failure curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cfd import AF

naca4 = AF.naca4                       # closed NACA 4-digit outline, CCW, chord 1, LE at the origin
polygon_area = AF.polygon_area


def inside_airfoil(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
    return AF.inside(points, outline)


def distance_to_outline(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
    return AF.distance(points, outline)


def sample_on_outline(outline: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    pts, _ = AF.sample_outline(outline, n, rng)
    return pts


def distance_torch(points, outline, q: float | None = None):
    """Differentiable distance to the closed polyline (torch).

    ``q=None``: exact minimum over segments. ``q>0``: smooth p-norm soft-min
    ``(sum d_i^-q)^(-1/q)``, still exactly zero on the wall but without the gradient kink along the
    trailing-edge bisector.
    """
    import torch

    a = outline
    b = torch.roll(outline, -1, dims=0)
    ab = b - a
    ab2 = (ab**2).sum(dim=1).clamp_min(1e-30)
    ap = points[:, None, :] - a[None]                        # (N, S, 2)
    tt = ((ap * ab[None]).sum(-1) / ab2).clamp(0.0, 1.0)
    diff = ap - tt[..., None] * ab[None]
    d2 = (diff**2).sum(-1)
    if q is None:
        return torch.sqrt(d2.min(dim=1).values + 1e-20)
    logd = 0.5 * torch.log(d2 + 1e-24)
    return torch.exp(-torch.logsumexp(-q * logd, dim=1) / q)


def wall_function(d, cfg_model: dict):
    """phi(d): zero on the wall, positive in the fluid. Multiplies the velocity outputs."""
    import torch

    if cfg_model.get("wall_fn", "tanh") == "linear":
        return d
    return torch.tanh(d / float(cfg_model.get("wall_length", 0.5)))


def surface_panels(outline: np.ndarray) -> dict[str, np.ndarray]:
    """Panel midpoints, lengths and outward (into the fluid) unit normals of the closed outline."""
    a, b = outline, np.roll(outline, -1, axis=0)
    mid = 0.5 * (a + b)
    d = b - a
    length = np.linalg.norm(d, axis=1)
    sign = 1.0 if polygon_area(outline) > 0 else -1.0       # CCW: outward normal = (dy, -dx)
    normal = sign * np.stack([d[:, 1], -d[:, 0]], axis=1) / np.maximum(length[:, None], 1e-30)
    return {"mid": mid, "length": length, "normal": normal}


def resample_outline(outline: np.ndarray, n: int) -> np.ndarray:
    """Points spaced uniformly in arc length along the closed outline."""
    closed = np.vstack([outline, outline[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    target = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(target, s, closed[:, 0]), np.interp(target, s, closed[:, 1])], axis=1)


def pick_representative(df: pd.DataFrame, split: str = "train") -> list[str]:
    """Thin symmetric, thick and strongly cambered airfoils of one split (distinct names).
    ``df`` needs columns airfoil, split, m, t."""
    tr = df[df.split == split].drop_duplicates("airfoil")
    picks: list[str] = []
    for order in (tr.assign(score=tr.t.rank() + tr.m.rank()).sort_values("score"),
                  tr.sort_values("t", ascending=False), tr.sort_values("m", ascending=False)):
        for name in order.airfoil:
            if name not in picks:
                picks.append(name)
                break
    return picks
