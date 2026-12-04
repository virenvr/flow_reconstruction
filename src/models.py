"""PINN architectures: coordinate MLP (Xavier, tanh), optional random Fourier features,
adaptive activations, and conditioning on (shape code, angle, Re) by concatenation or FiLM.

The network returns raw outputs ``N(x, y | c)``; ``physics.make_field_fn`` turns them into
(u, v, p), applying the SDF hard wall and the optional streamfunction form.
"""
from __future__ import annotations


import torch
import torch.nn as nn

from src.dataset import COND_DIM


class AdaptiveTanh(nn.Module):
    """tanh(n * a * x) with a trainable slope a (layer-wise adaptive activation, Jagtap et al.)."""

    def __init__(self, n: float = 10.0):
        super().__init__()
        self.n = n
        self.a = nn.Parameter(torch.tensor(1.0 / n))

    def forward(self, x):
        return torch.tanh(self.n * self.a * x)


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


def make_activation(name: str) -> nn.Module:
    return {"tanh": nn.Tanh, "adaptive_tanh": AdaptiveTanh, "sin": Sin, "gelu": nn.GELU}[name]()


class FourierFeatures(nn.Module):
    """[cos(Bx), sin(Bx)] with fixed B ~ N(0, sigma^2), on coordinates scaled to [-1, 1]."""

    def __init__(self, in_dim: int, n_features: int, sigma: float):
        super().__init__()
        self.register_buffer("B", torch.randn(in_dim, n_features) * sigma)
        self.out_dim = 2 * n_features

    def forward(self, x):
        z = x @ self.B
        return torch.cat([torch.cos(z), torch.sin(z)], dim=-1)


class PINN(nn.Module):
    """Coordinate MLP with optional conditioning.

    conditioning = none   : input (x, y)
                 = concat : input (x, y, c) with c the 5 case numbers
                 = film   : hypernetwork c -> (gamma, beta) per hidden layer
    """

    def __init__(self, mcfg: dict, domain: dict):
        super().__init__()
        self.mcfg = mcfg
        self.conditioning = mcfg.get("conditioning", "none")
        self.output = mcfg.get("output", "uvp")
        n_out = 2 if self.output == "streamfunction" else 3
        width, depth = int(mcfg["hidden_width"]), int(mcfg["hidden_layers"])

        lo = torch.tensor([domain["x_min"], domain["y_min"]], dtype=torch.float32)
        hi = torch.tensor([domain["x_max"], domain["y_max"]], dtype=torch.float32)
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)

        ff = mcfg.get("fourier_features", {}) or {}
        self.ff = FourierFeatures(2, int(ff["n_features"]), float(ff["sigma"])) if ff.get("enabled") else None
        in_dim = self.ff.out_dim if self.ff is not None else 2
        if self.conditioning == "concat":
            in_dim += COND_DIM

        self.layers = nn.ModuleList()
        self.acts = nn.ModuleList()
        dims = [in_dim] + [width] * depth
        for i in range(depth):
            self.layers.append(nn.Linear(dims[i], dims[i + 1]))
            self.acts.append(make_activation(mcfg.get("activation", "tanh")))
        self.head = nn.Linear(width, n_out)

        if self.conditioning == "film":
            hid = list(mcfg.get("film_hidden", [128, 128, 128]))
            mods, d = [], COND_DIM
            for h in hid:
                mods += [nn.Linear(d, h), nn.Tanh()]
                d = h
            self.film_body = nn.Sequential(*mods)
            self.film_out = nn.Linear(d, 2 * width * depth)
            nn.init.zeros_(self.film_out.weight)
            nn.init.zeros_(self.film_out.bias)   # starts as identity: gamma = 1, beta = 0
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for lin in list(self.layers) + [self.head]:
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)

    def scale_xy(self, xy):
        return 2.0 * (xy - self.lo) / (self.hi - self.lo) - 1.0

    def forward(self, xy, cond=None):
        h = self.scale_xy(xy)
        if self.ff is not None:
            h = self.ff(h)
        if self.conditioning == "concat":
            h = torch.cat([h, cond], dim=-1)
        film = None
        if self.conditioning == "film":
            film = self.film_out(self.film_body(cond)).view(xy.shape[0], len(self.layers), 2, -1)
        for i, (lin, act) in enumerate(zip(self.layers, self.acts)):
            z = lin(h)
            if film is not None:
                z = (1.0 + film[:, i, 0]) * z + film[:, i, 1]
            h = act(z)
        return self.head(h)


def build_model(cfg: dict) -> PINN:
    mcfg = cfg["model"]
    if cfg["training"]["mode"] == "conditioned" and mcfg.get("conditioning", "none") == "none":
        raise ValueError("training.mode=conditioned needs model.conditioning = concat or film")
    if cfg["training"]["mode"] == "single_case" and mcfg.get("conditioning", "none") != "none":
        raise ValueError("training.mode=single_case expects model.conditioning = none")
    from src.cfd import DOMAIN

    return PINN(mcfg, DOMAIN)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
