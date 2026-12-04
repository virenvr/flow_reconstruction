"""Unit tests: NS residuals vanish on the analytic Kovasznay flow; geometry agrees with the generator."""
import numpy as np
import torch

from src.cfd import AF
from src.geometry import distance_to_outline, distance_torch, naca4, polygon_area
from src.physics import kovasznay_residual_check


def test_kovasznay_residuals_vanish():
    res = kovasznay_residual_check(n=2000, re=40.0)
    for k, v in res.items():
        assert v < 1e-8, f"{k} residual {v}"


def test_generator_outline_valid():
    o = naca4(0.04, 0.4, 0.12)
    assert o.shape == (200, 2)
    assert polygon_area(o) > 0
    assert AF.is_valid(o)


def test_torch_distance_matches_generator_and_is_zero_on_wall():
    o = naca4(0.02, 0.4, 0.12)
    rng = np.random.default_rng(0)
    pts = rng.uniform([-1, -1], [2, 1], (500, 2))
    d_np = distance_to_outline(pts, o)
    d_t = distance_torch(torch.tensor(pts), torch.tensor(o)).numpy()
    assert np.allclose(d_np, d_t, atol=1e-6)
    d_soft = distance_torch(torch.tensor(o[:10]), torch.tensor(o), q=20).numpy()
    assert np.all(d_soft < 1e-6)
