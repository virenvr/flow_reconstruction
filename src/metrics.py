"""Field, physics and aerodynamic metrics, plus diagnostics (near-wall error, sensor-distance
error, residual spectra, empirical NTK spectrum)."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from src.cfd import DOMAIN
from src.dataset import Case, load_fields
from src.geometry import inside_airfoil, resample_outline, surface_panels
from src.physics import PointBatch, build_batch, make_field_fn, ns_residuals

FIELDS = ("u", "v", "p")


# ============================================================================ basic errors
def rel_l2(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1e-12))


def rel_l2_pressure(pred: np.ndarray, true: np.ndarray) -> float:
    """Pressure is defined up to a constant: remove both means first."""
    return rel_l2(pred - pred.mean(), true - true.mean())


def field_errors(pred: dict, true: dict) -> dict[str, float]:
    out = {"rel_l2_u": rel_l2(pred["u"], true["u"]), "rel_l2_v": rel_l2(pred["v"], true["v"]),
           "rel_l2_p": rel_l2_pressure(pred["p"], true["p"])}
    out["rel_l2_mean"] = float(np.mean([out["rel_l2_u"], out["rel_l2_v"], out["rel_l2_p"]]))
    vp = np.stack([pred["u"], pred["v"]], 1)
    vt = np.stack([true["u"], true["v"]], 1)
    out["rel_l2_vel"] = rel_l2(vp, vt)
    return out


# ============================================================================ prediction
def case_batch(case: Case, xy: np.ndarray, device, conditioned: bool) -> PointBatch:
    outline = torch.as_tensor(case.outline, dtype=torch.float32, device=device)
    return build_batch([{"xy": xy, "re": case.re, "aoa": case.aoa, "cond": case.cond, "outline": outline}],
                       device, conditioned)


def predict(model, cfg: dict, case: Case, xy: np.ndarray, device, chunk: int = 8192) -> dict[str, np.ndarray]:
    """Model (u, v, p) at the given points."""
    conditioned = cfg["training"]["mode"] == "conditioned"
    need_grad = cfg["model"].get("output", "uvp") == "streamfunction"
    outs = {k: [] for k in FIELDS}
    model.eval()
    for s in range(0, len(xy), chunk):
        b = case_batch(case, xy[s:s + chunk], device, conditioned)
        with torch.set_grad_enabled(need_grad):
            if need_grad:
                b.requires_grad_()
            u, v, p = make_field_fn(model, b, cfg["model"])(b.xy)
        for k, t in zip(FIELDS, (u, v, p)):
            outs[k].append(t.detach().cpu().numpy())
    model.train()
    return {k: np.concatenate(v) for k, v in outs.items()}


def residuals(model, cfg: dict, case: Case, xy: np.ndarray, device, chunk: int = 4096) -> dict[str, np.ndarray]:
    """Per-point NS residuals (continuity, x-mom, y-mom) at the given points."""
    conditioned = cfg["training"]["mode"] == "conditioned"
    outs = {k: [] for k in ("cont", "xmom", "ymom")}
    model.eval()
    for s in range(0, len(xy), chunk):
        b = case_batch(case, xy[s:s + chunk], device, conditioned).requires_grad_()
        r = ns_residuals(make_field_fn(model, b, cfg["model"]), b.xy, b.re)
        for k in outs:
            outs[k].append(r[k].detach().cpu().numpy())
    model.train()
    return {k: np.concatenate(v) for k, v in outs.items()}


def boundary_residuals(model, cfg: dict, case: Case, device, n: int = 400) -> dict[str, float]:
    rng = np.random.default_rng(0)
    from src.collocation import sample_boundaries, sample_wall

    bnd = sample_boundaries(DOMAIN, n, rng)
    a = math.radians(case.aoa)
    far = np.concatenate([bnd["inlet"], bnd["top"], bnd["bottom"]])
    pf = predict(model, cfg, case, far, device)
    po = predict(model, cfg, case, bnd["outlet"], device)
    pw = predict(model, cfg, case, sample_wall(case.outline, n, rng), device)
    return {
        "bc_farfield": float(np.mean((pf["u"] - math.cos(a)) ** 2 + (pf["v"] - math.sin(a)) ** 2)),
        "bc_outlet": float(np.mean(po["p"] ** 2)),
        "bc_wall": float(np.mean(pw["u"] ** 2 + pw["v"] ** 2)),
    }


# ============================================================================ surface / forces
def surface_metrics(model, cfg: dict, case: Case, fields: dict, device, n_panels: int = 400) -> dict:
    """Surface Cp, and C_l, C_d from integrating pressure and viscous traction over the outline."""
    outline = resample_outline(case.outline.astype(np.float64), n_panels)
    pan = surface_panels(outline)
    mid, nrm, ln = pan["mid"], pan["normal"], pan["length"]
    conditioned = cfg["training"]["mode"] == "conditioned"
    # Evaluate a hair inside the fluid: the unsigned distance has a kink exactly on the wall.
    probe = mid + 1e-4 * nrm
    b = case_batch(case, probe.astype(np.float32), device, conditioned).requires_grad_()
    model.eval()
    from src.physics import grad as dgrad

    u, v, p = make_field_fn(model, b, cfg["model"])(b.xy)
    gu, gv = dgrad(u, b.xy), dgrad(v, b.xy)
    model.train()
    nu = 1.0 / case.re
    n_t = torch.as_tensor(nrm, dtype=torch.float32, device=device)
    # traction on the body: sigma . n, sigma = -p I + nu (grad u + grad u^T); n points into the fluid
    sxx, syy = -p + 2 * nu * gu[:, 0], -p + 2 * nu * gv[:, 1]
    sxy = nu * (gu[:, 1] + gv[:, 0])
    tx = sxx * n_t[:, 0] + sxy * n_t[:, 1]
    ty = sxy * n_t[:, 0] + syy * n_t[:, 1]
    ln_t = torch.as_tensor(ln, dtype=torch.float32, device=device)
    fx, fy = float((tx * ln_t).sum()), float((ty * ln_t).sum())
    a = math.radians(case.aoa)
    cd_pred = 2.0 * (fx * math.cos(a) + fy * math.sin(a))
    cl_pred = 2.0 * (-fx * math.sin(a) + fy * math.cos(a))
    cp_pred = 2.0 * p.detach().cpu().numpy()

    if "surf_p" in fields:
        cp_true = 2.0 * griddata(np.stack([fields["surf_x"], fields["surf_y"]], 1), fields["surf_p"], mid,
                                 method="nearest")
    else:   # fallback: nearest cell-centre pressure (less accurate)
        tree = cKDTree(np.stack([fields["x"], fields["y"]], 1))
        cp_true = 2.0 * fields["p"][tree.query(mid)[1]]
    out = {"cp_err": rel_l2(cp_pred, cp_true), "cl_pred": cl_pred, "cd_pred": cd_pred,
           "cl_true": case.cl, "cd_true": case.cd,
           "cl_err": abs(cl_pred - case.cl) / max(abs(case.cl), 1e-3) if np.isfinite(case.cl) else np.nan,
           "cd_err": abs(cd_pred - case.cd) / max(abs(case.cd), 1e-3) if np.isfinite(case.cd) else np.nan}
    out["_cp"] = {"s": np.concatenate([[0], np.cumsum(ln)[:-1]]), "x": mid[:, 0], "pred": cp_pred, "true": cp_true}
    return out


# ============================================================================ spectra / NTK
def regular_grid(case: Case, n: int, window=(-1.0, 3.0, -1.5, 1.5)):
    x0, x1, y0, y1 = window
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    mask = ~inside_airfoil(pts, case.outline)
    return pts, mask, gx.shape


def high_freq_fraction(grid_values: np.ndarray, cut: float = 0.25) -> float:
    """Share of spectral energy above ``cut`` x the Nyquist wavenumber (2-D FFT)."""
    f = np.fft.fftshift(np.fft.fft2(grid_values - grid_values.mean()))
    e = np.abs(f) ** 2
    ky, kx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(grid_values.shape[0])),
                         np.fft.fftshift(np.fft.fftfreq(grid_values.shape[1])), indexing="ij")
    k = np.sqrt(kx**2 + ky**2) / 0.5
    tot = e.sum()
    return float(e[k > cut].sum() / tot) if tot > 0 else 0.0


def ntk_spectrum(model, cfg: dict, case: Case, device, n_points: int = 500, seed: int = 0) -> dict[str, np.ndarray]:
    """Eigenvalues of the empirical NTK of the x-momentum residual (K_rr) and of u (K_uu) on a
    fixed random subset of interior points."""
    from src.collocation import sample_interior

    rng = np.random.default_rng(seed)
    xy = sample_interior(case.outline, DOMAIN, n_points, cfg["collocation"], case.aoa, rng)
    conditioned = cfg["training"]["mode"] == "conditioned"
    b = case_batch(case, xy, device, conditioned).requires_grad_()
    r = ns_residuals(make_field_fn(model, b, cfg["model"]), b.xy, b.re)
    params = [p for p in model.parameters() if p.requires_grad]
    out = {}
    for key in ("xmom", "u"):
        rows = []
        vec = r[key]
        for i in range(vec.shape[0]):
            gs = torch.autograd.grad(vec[i], params, retain_graph=True, allow_unused=True)
            rows.append(torch.cat([g.reshape(-1) for g in gs if g is not None]).detach().cpu())
        J = torch.stack(rows).double()
        K = J @ J.T
        out[key] = np.sort(np.linalg.eigvalsh(K.numpy()))[::-1]
    return out


# ============================================================================ per-case evaluation
def evaluate_case(model, cfg: dict, case: Case, device, max_points: int | None = None,
                  diagnostics: bool = False, surface: bool = True, keep_fields: bool = False,
                  seed: int = 0) -> dict:
    """All metrics for one case against its full CFD field (optionally subsampled)."""
    fields = load_fields(cfg, case)
    n = len(fields["x"])
    idx = np.arange(n)
    if max_points is not None and n > max_points:
        idx = np.random.default_rng(seed).choice(n, max_points, replace=False)
    xy = np.stack([fields["x"][idx], fields["y"][idx]], 1).astype(np.float32)
    true = {k: fields[k][idx] for k in FIELDS}

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred = predict(model, cfg, case, xy, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    out = {"airfoil": case.airfoil, "airfoil_id": case.airfoil_id, "batch": case.batch, "aoa": case.aoa, "re": case.re, "split": case.split,
           "m": case.m, "p": case.p, "t": case.t, "n_points": len(idx),
           "inference_time_s": time.perf_counter() - t0, "cfd_time_s": case.solve_time_s}
    out.update(field_errors(pred, true))

    r_idx = np.random.default_rng(seed + 1).choice(len(xy), min(len(xy), 4000), replace=False)
    res = residuals(model, cfg, case, xy[r_idx], device)
    for k, v in res.items():
        out[f"pde_{k}"] = float(np.mean(v**2))
    out["pde_mean"] = float(np.mean([out["pde_cont"], out["pde_xmom"], out["pde_ymom"]]))
    out["cont_abs_mean"] = float(np.mean(np.abs(res["cont"])))

    ps = predict(model, cfg, case, case.sensor_xy, device)
    out["sensor_err"] = rel_l2(np.stack([ps["u"], ps["v"]], 1), case.sensor_uv)
    out.update(boundary_residuals(model, cfg, case, device))
    if surface:
        sm = surface_metrics(model, cfg, case, fields, device)
        cp = sm.pop("_cp")
        out.update(sm)
        if keep_fields:
            out["_cp"] = cp

    if diagnostics:
        wd = fields["wall_d"][idx]
        err = np.sqrt((pred["u"] - true["u"]) ** 2 + (pred["v"] - true["v"]) ** 2)
        near, far = wd < 0.1, wd > 1.0
        out["err_near_wall"] = float(np.sqrt(np.mean(err[near] ** 2))) if near.any() else np.nan
        out["err_far"] = float(np.sqrt(np.mean(err[far] ** 2))) if far.any() else np.nan
        out["wall_error_ratio"] = out["err_near_wall"] / max(out["err_far"], 1e-12)
        sd = cKDTree(case.sensor_xy).query(xy)[0]
        q_lo, q_hi = np.quantile(sd, [0.25, 0.75])
        out["err_close_sensor"] = float(np.sqrt(np.mean(err[sd <= q_lo] ** 2)))
        out["err_far_sensor"] = float(np.sqrt(np.mean(err[sd >= q_hi] ** 2)))
        out["sensor_distance_ratio"] = out["err_far_sensor"] / max(out["err_close_sensor"], 1e-12)
        out["sensor_overfit_ratio"] = out["rel_l2_vel"] / max(out["sensor_err"], 1e-6)
        # spectra on a regular grid around the airfoil
        g = int(cfg["diagnostics"].get("spectrum_grid", 128))
        gpts, mask, shape = regular_grid(case, g)
        gres = residuals(model, cfg, case, gpts[mask], device)
        rgrid = np.zeros(len(gpts))
        rgrid[mask] = np.sqrt(gres["xmom"] ** 2 + gres["ymom"] ** 2 + gres["cont"] ** 2)
        out["residual_high_freq"] = high_freq_fraction(rgrid.reshape(shape))
        gpred = predict(model, cfg, case, gpts[mask], device)
        gtrue_u = griddata(np.stack([fields["x"], fields["y"]], 1), fields["u"], gpts[mask], method="linear")
        egrid = np.zeros(len(gpts))
        egrid[mask] = np.nan_to_num(gpred["u"] - gtrue_u)
        out["error_high_freq"] = high_freq_fraction(egrid.reshape(shape))
        if keep_fields:
            out["_grid"] = {"pts": gpts, "mask": mask, "shape": shape, "residual": rgrid, "error": egrid}
            out["_wall_d"] = wd
            out["_err"] = err
            out["_sensor_d"] = sd
    if keep_fields:
        out["_xy"], out["_pred"], out["_true"] = xy, pred, true
    return out


def evaluate_cases(model, cfg: dict, cases: list[Case], device, max_points: int | None = None,
                   diagnostics: bool = False, surface: bool = True) -> pd.DataFrame:
    rows = [evaluate_case(model, cfg, c, device, max_points, diagnostics, surface) for c in cases]
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, prefix: str = "") -> dict[str, float]:
    keys = ["rel_l2_u", "rel_l2_v", "rel_l2_p", "rel_l2_mean", "rel_l2_vel", "pde_mean", "pde_cont",
            "pde_xmom", "pde_ymom", "cont_abs_mean", "sensor_err", "bc_farfield", "bc_outlet", "bc_wall",
            "cp_err", "cl_err", "cd_err", "wall_error_ratio", "sensor_distance_ratio",
            "sensor_overfit_ratio", "residual_high_freq", "error_high_freq", "inference_time_s"]
    return {f"{prefix}{k}": float(np.nanmean(df[k])) for k in keys if k in df and df[k].notna().any()}


def aoa_bin(aoa: float) -> str:
    if aoa < 0:
        return "neg (<0)"
    if aoa <= 6:
        return "low (0-6)"
    return "high (8-12)"


def slice_errors(df: pd.DataFrame, metric: str = "rel_l2_mean") -> dict[str, float]:
    """Mean metric per Re and per AoA bin (used by the pilot guardrail)."""
    out = {f"re_{r:g}": float(v) for r, v in df.groupby("re")[metric].mean().items()}
    out.update({f"aoa_{b}": float(v) for b, v in df.groupby(df.aoa.map(aoa_bin))[metric].mean().items()})
    return out
