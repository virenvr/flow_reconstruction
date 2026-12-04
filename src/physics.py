"""Steady 2-D incompressible Navier-Stokes residuals and boundary residuals via autograd.

Non-dimensional (chord = 1, U_inf = 1, nu = 1/Re):
    continuity : u_x + v_y = 0
    x-momentum : u u_x + v u_y + p_x - (u_xx + u_yy) / Re = 0
    y-momentum : u v_x + v v_y + p_y - (v_xx + v_yy) / Re = 0

Points from several cases are handled together in a ``PointBatch`` (each point carries its
case's Re, angle and conditioning vector; ``groups`` map point ranges to airfoil outlines so the
wall function phi(d) can be computed differentiably per case).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

from src.geometry import distance_torch, wall_function

FieldFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass
class PointBatch:
    xy: torch.Tensor                       # (N, 2)
    re: torch.Tensor                       # (N,)
    alpha: torch.Tensor                    # (N,) radians
    cond: torch.Tensor | None              # (N, 5) or None
    groups: list[tuple[int, int, torch.Tensor]]   # (start, end, outline (S,2))
    target: torch.Tensor | None = None     # (N, 2) sensor readings, if any

    def __len__(self) -> int:
        return self.xy.shape[0]

    def requires_grad_(self) -> "PointBatch":
        self.xy = self.xy.detach().requires_grad_(True)
        return self


def build_batch(parts: list[dict], device: torch.device, conditioned: bool) -> PointBatch:
    """``parts``: dicts with keys xy (n,2) np, re, aoa (deg), cond (5,), outline (S,2) torch, [target]."""
    xs, res, als, conds, groups, targets = [], [], [], [], [], []
    start = 0
    for p in parts:
        n = len(p["xy"])
        if n == 0:
            continue
        xs.append(torch.as_tensor(p["xy"], dtype=torch.float32))
        res.append(torch.full((n,), float(p["re"])))
        als.append(torch.full((n,), math.radians(float(p["aoa"]))))
        if conditioned:
            conds.append(torch.as_tensor(p["cond"], dtype=torch.float32).expand(n, -1))
        if "target" in p:
            targets.append(torch.as_tensor(p["target"], dtype=torch.float32))
        groups.append((start, start + n, p["outline"]))
        start += n
    if not xs:
        raise ValueError("Empty point batch")
    return PointBatch(
        xy=torch.cat(xs).to(device), re=torch.cat(res).to(device), alpha=torch.cat(als).to(device),
        cond=torch.cat(conds).to(device) if conditioned else None, groups=groups,
        target=torch.cat(targets).to(device) if targets else None)


def grad(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """df/dx for a per-point scalar field f (N,) w.r.t. points x (N, 2)."""
    return torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]


def wall_phi(batch: PointBatch, xy: torch.Tensor, mcfg: dict) -> torch.Tensor:
    """phi(d) per point, differentiable w.r.t. xy, one distance function per case group."""
    q = mcfg.get("sdf_softmin_q")
    parts = []
    for s, e, outline in batch.groups:
        d = distance_torch(xy[s:e], outline.to(xy.dtype), q)
        parts.append(wall_function(d, mcfg))
    return torch.cat(parts)


def make_field_fn(model, batch: PointBatch, mcfg: dict) -> FieldFn:
    """Return xy -> (u, v, p), composing the raw network outputs with the hard wall and the
    streamfunction option. ``xy`` must be ``batch.xy`` (or have the same layout)."""
    hard = bool(mcfg.get("hard_bc", True))
    stream = mcfg.get("output", "uvp") == "streamfunction"

    def fn(xy: torch.Tensor):
        raw = model(xy, batch.cond)
        if stream:
            psi = raw[:, 0]
            if hard:
                psi = wall_phi(batch, xy, mcfg) ** 2 * psi   # psi = 0 and grad(psi) = 0 on the wall
            g = grad(psi, xy)
            u, v = g[:, 1], -g[:, 0]
            p = raw[:, 1]
        else:
            u, v, p = raw[:, 0], raw[:, 1], raw[:, 2]
            if hard:
                phi = wall_phi(batch, xy, mcfg)
                u, v = phi * u, phi * v
        return u, v, p

    return fn


def ns_residuals(field_fn: FieldFn, xy: torch.Tensor, re: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-point continuity and momentum residuals (steady, incompressible)."""
    u, v, p = field_fn(xy)
    gu, gv, gp = grad(u, xy), grad(v, xy), grad(p, xy)
    u_x, u_y, v_x, v_y = gu[:, 0], gu[:, 1], gv[:, 0], gv[:, 1]
    u_xx, u_yy = grad(u_x, xy)[:, 0], grad(u_y, xy)[:, 1]
    v_xx, v_yy = grad(v_x, xy)[:, 0], grad(v_y, xy)[:, 1]
    nu = 1.0 / re
    return {
        "cont": u_x + v_y,
        "xmom": u * u_x + v * u_y + gp[:, 0] - nu * (u_xx + u_yy),
        "ymom": u * v_x + v * v_y + gp[:, 1] - nu * (v_xx + v_yy),
        "u": u, "v": v, "p": p,
    }


def farfield_residual(field_fn: FieldFn, batch: PointBatch) -> torch.Tensor:
    """Inlet / top / bottom: u = cos(alpha), v = sin(alpha). Returns (N, 2)."""
    u, v, _ = field_fn(batch.xy)
    return torch.stack([u - torch.cos(batch.alpha), v - torch.sin(batch.alpha)], dim=1)


def outlet_residual(field_fn: FieldFn, batch: PointBatch, zero_grad: bool) -> torch.Tensor:
    """Outlet: p = 0 (+ optional du/dx = dv/dx = 0)."""
    u, v, p = field_fn(batch.xy)
    cols = [p]
    if zero_grad:
        cols += [grad(u, batch.xy)[:, 0], grad(v, batch.xy)[:, 0]]
    return torch.stack(cols, dim=1)


def wall_residual(field_fn: FieldFn, batch: PointBatch) -> torch.Tensor:
    """No-slip u = v = 0 (identically zero with the hard wall)."""
    u, v, _ = field_fn(batch.xy)
    return torch.stack([u, v], dim=1)


# ============================================================================ analytic test flow
def kovasznay(xy: torch.Tensor, re: float = 40.0):
    """Kovasznay flow: an exact steady NS solution, used to unit-test the residuals."""
    lam = re / 2.0 - math.sqrt(re**2 / 4.0 + 4.0 * math.pi**2)
    x, y = xy[:, 0], xy[:, 1]
    e = torch.exp(lam * x)
    u = 1.0 - e * torch.cos(2 * math.pi * y)
    v = lam / (2 * math.pi) * e * torch.sin(2 * math.pi * y)
    p = 0.5 * (1.0 - torch.exp(2 * lam * x))
    return u, v, p


def kovasznay_residual_check(n: int = 2000, re: float = 40.0, seed: int = 0) -> dict[str, float]:
    """Max |residual| of the analytic Kovasznay field through ``ns_residuals`` (should be ~0)."""
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g, dtype=torch.float64)
    xy[:, 0] = xy[:, 0] * 1.5 - 0.5
    xy[:, 1] = xy[:, 1] * 2.0 - 0.5
    xy.requires_grad_(True)
    res = ns_residuals(lambda z: kovasznay(z, re), xy, torch.full((n,), re, dtype=torch.float64))
    return {k: float(res[k].abs().max()) for k in ("cont", "xmom", "ymom")}
