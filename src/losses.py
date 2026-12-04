"""Loss terms (data / PDE / BC) and weighting schemes.

    L = lambda_data * L_data + lambda_pde * L_pde + lambda_bc * L_bc

Weighting: ``fixed``; ``grad_norm`` (learning-rate annealing, Wang et al. 2021);
``ntk`` (NTK-trace weights, Wang et al. 2022); ``self_adaptive`` (trainable min-max weights,
softmax-normalised so they stay bounded).
"""
from __future__ import annotations

import torch

from src.physics import (PointBatch, farfield_residual, make_field_fn, ns_residuals,
                         outlet_residual, wall_residual)

TERMS = ("data", "pde", "bc")


def compute_losses(model, batches: dict[str, PointBatch], cfg: dict, return_residuals: bool = False) -> dict:
    """Return a dict of scalar loss tensors (and optionally per-point residual tensors).

    ``batches`` keys: sensors, interior, farfield, outlet, [wall].
    """
    mcfg, lcfg = cfg["model"], cfg["loss"]
    out: dict = {}
    res_vec: dict[str, torch.Tensor] = {}

    for b in batches.values():
        b.requires_grad_()

    # Data: sensor velocities
    sb = batches["sensors"]
    fn = make_field_fn(model, sb, mcfg)
    u, v, _ = fn(sb.xy)
    err = torch.stack([u, v], 1) - sb.target
    out["data"] = (err**2).mean()
    res_vec["data"] = err.reshape(-1)

    # PDE
    ib = batches["interior"]
    fn = make_field_fn(model, ib, mcfg)
    r = ns_residuals(fn, ib.xy, ib.re)
    terms = lcfg.get("pde_terms", ["cont", "xmom", "ymom"])
    for k in ("cont", "xmom", "ymom"):
        out[f"pde_{k}"] = (r[k] ** 2).mean()
    out["pde"] = sum(out[f"pde_{k}"] for k in terms)
    res_vec["pde"] = torch.cat([r[k] for k in terms])
    if return_residuals:
        out["_interior_residual"] = torch.sqrt(sum(r[k] ** 2 for k in terms)).detach()

    # Boundary conditions
    bc_parts, bc_vecs = [], []
    fb = batches["farfield"]
    rf = farfield_residual(make_field_fn(model, fb, mcfg), fb)
    out["bc_farfield"] = (rf**2).mean()
    bc_parts.append(out["bc_farfield"])
    bc_vecs.append(rf.reshape(-1))
    ob = batches["outlet"]
    ro = outlet_residual(make_field_fn(model, ob, mcfg), ob, bool(lcfg.get("outlet_zero_grad", True)))
    out["bc_outlet"] = (ro**2).mean()
    bc_parts.append(out["bc_outlet"])
    bc_vecs.append(ro.reshape(-1))
    if "wall" in batches and not mcfg.get("hard_bc", True):
        wb = batches["wall"]
        rw = wall_residual(make_field_fn(model, wb, mcfg), wb)
        out["bc_wall"] = (rw**2).mean()
        bc_parts.append(out["bc_wall"])
        bc_vecs.append(rw.reshape(-1))
    out["bc"] = sum(bc_parts)
    res_vec["bc"] = torch.cat(bc_vecs)
    out["_vectors"] = res_vec
    return out


def param_list(model) -> list[torch.Tensor]:
    return [p for p in model.parameters() if p.requires_grad]


def term_gradients(model, losses: dict) -> dict[str, dict[str, float]]:
    """L2 norm, max |g| and mean |g| of d(term)/d(theta) for each loss term."""
    params = param_list(model)
    stats = {}
    for k in TERMS:
        loss = losses[k]
        if not loss.requires_grad:
            stats[k] = {"norm": 0.0, "max": 0.0, "mean": 0.0}
            continue
        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        flat = torch.cat([g.reshape(-1) for g in gs if g is not None])
        stats[k] = {"norm": float(flat.norm()), "max": float(flat.abs().max()),
                    "mean": float(flat.abs().mean())}
    return stats


def ntk_traces(model, losses: dict, n_points: int, generator: torch.Generator | None = None) -> dict[str, float]:
    """Mean diagonal of the empirical NTK of each term's residual vector, from ``n_points``
    random entries: tr(K)/n ~ mean_i ||d r_i / d theta||^2."""
    params = param_list(model)
    out = {}
    for k in TERMS:
        vec = losses["_vectors"][k]
        n = min(n_points, vec.numel())
        idx = torch.randperm(vec.numel(), generator=generator)[:n]
        acc = 0.0
        for i in idx.tolist():
            gs = torch.autograd.grad(vec[i], params, retain_graph=True, allow_unused=True)
            acc += float(sum((g**2).sum() for g in gs if g is not None))
        out[k] = acc / max(n, 1)
    return out


class LossWeighter:
    """Holds the lambda weights and updates them according to ``loss.weighting``."""

    def __init__(self, cfg: dict, device: torch.device):
        lcfg = cfg["loss"]
        self.scheme = lcfg.get("weighting", "fixed")
        self.base = {k: float(lcfg["weights"][k]) for k in TERMS}
        self.lam = dict(self.base)
        self.alpha = float(lcfg.get("weighting_alpha", 0.9))
        self.every = int(lcfg.get("weighting_every", 1000))
        self.ntk_points = int(lcfg.get("ntk_points", 64))
        self.logits = None
        if self.scheme == "self_adaptive":
            self.logits = torch.zeros(len(TERMS), device=device, requires_grad=True)
            self.sa_opt = torch.optim.Adam([self.logits], lr=1e-3)
        if self.scheme not in ("fixed", "grad_norm", "ntk", "self_adaptive"):
            raise ValueError(f"Unknown weighting scheme {self.scheme}")

    def weights_tensor(self):
        if self.scheme == "self_adaptive":
            base = torch.tensor([self.base[k] for k in TERMS], device=self.logits.device)
            active = (base > 0).float()
            w = torch.softmax(self.logits.masked_fill(active == 0, -1e9), 0) * active.sum() * base
            return {k: w[i] for i, k in enumerate(TERMS)}
        return {k: self.lam[k] for k in TERMS}

    def total(self, losses: dict) -> torch.Tensor:
        w = self.weights_tensor()
        return sum(w[k] * losses[k] for k in TERMS)

    def needs_update(self, it: int) -> bool:
        return self.scheme in ("grad_norm", "ntk") and it > 0 and it % self.every == 0

    def update(self, model, losses: dict) -> None:
        """Recompute lambda for grad_norm / ntk (call before backward)."""
        if self.scheme == "grad_norm":
            g = term_gradients(model, losses)
            ref = g["pde"]["max"]
            for k in ("data", "bc"):
                if self.base[k] > 0 and g[k]["mean"] > 0 and self.base["pde"] > 0:
                    hat = ref / g[k]["mean"] * self.base[k]
                    self.lam[k] = self.alpha * self.lam[k] + (1 - self.alpha) * hat
        elif self.scheme == "ntk":
            tr = ntk_traces(model, losses, self.ntk_points)
            active = [k for k in TERMS if self.base[k] > 0 and tr[k] > 0]
            total = sum(tr[k] for k in active)
            for k in active:
                hat = total / tr[k] * self.base[k]
                self.lam[k] = self.alpha * self.lam[k] + (1 - self.alpha) * hat

    def ascent_step(self) -> None:
        """Self-adaptive: gradient ascent on the weight logits (call after backward)."""
        if self.scheme == "self_adaptive" and self.logits.grad is not None:
            self.logits.grad.neg_()
            self.sa_opt.step()
            self.sa_opt.zero_grad()

    def current(self) -> dict[str, float]:
        w = self.weights_tensor()
        return {k: float(w[k].detach()) if torch.is_tensor(w[k]) else float(w[k]) for k in TERMS}
