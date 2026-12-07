"""Estimate the Reynolds number from sensor data, then give it to the trained conditioned model.

Two ways to get Re, depending on what the sensors measure:

1. physical  -- real sensors in m/s (an experiment). Re = U_inf * c / nu:
       nu    from the air temperature and pressure (Sutherland's law + ideal gas),
       U_inf from the far-field sensors (median speed, wake excluded),
       alpha from the far-field flow direction (unless --aoa is given).
   The readings are then made nondimensional (x/c, y/c, u/U_inf, v/U_inf) and the model reconstructs
   the full field at the estimated Re and angle.

       python -m src.estimate_re physical --run_id <run_id> --sensors my_sensors.csv \
           --chord 0.15 --temperature 21.5 --airfoil afl_012          # or --naca 0.02 0.4 0.12
   my_sensors.csv: columns x, y, u, v (metres, m/s); leading edge at (0, 0), chord along +x.

2. inverse   -- dataset cases, whose sensors are nondimensional (U_inf = 1), so speed carries no Re
   information. Re is found as the value for which the trained model best explains the 25 sensor
   readings together with the Navier-Stokes residual: the model's own training loss
   L(Re) = L_data + w * L_pde, scanned over Re and refined around the minimum.

       python -m src.estimate_re inverse --run_id <run_id> --split val --max_cases 20
       python -m src.estimate_re inverse --run_id <run_id> --airfoil afl_072 --aoa 10 --re 900

   Each case is reported with the true Re next to the estimate, and its field is reconstructed with
   the estimated Re and compared with CFD (and with the model given the true Re).

Outputs: outputs/<run_id>/re_estimation/ (re_estimates.csv, plots/, fields .npz for physical mode);
the log goes to logs/<estimate run id>/ like every other run. Test cases are never used here.
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
import torch

from src import plotting
from src.cfd import AF, C, DOMAIN, load_pool
from src.collocation import sample_interior
from src.config import add_config_args, config_from_args, load_config
from src.dataset import Case, load_fields, select_cases
from src.logger import log_exceptions
from src.metrics import field_errors, predict
from src.physics import build_batch, make_field_fn, ns_residuals
from src.utils import find_run, get_device, init_run, seed_everything

R_AIR = 287.05          # J / (kg K)


# ============================================================================ physical mode
def air_nu(t_celsius: float, p_pa: float = 101325.0) -> float:
    """Kinematic viscosity of air (m^2/s): Sutherland's law for mu, ideal gas for rho."""
    t = t_celsius + 273.15
    mu = 1.716e-5 * (t / 273.15) ** 1.5 * (273.15 + 110.4) / (t + 110.4)
    return mu / (p_pa / (R_AIR * t))


def freestream_from_sensors(xy: np.ndarray, uv: np.ndarray, chord: float, min_dist: float = 2.0):
    """U_inf (median speed) and alpha (median flow direction) from sensors far from the airfoil,
    leaving out the region behind the trailing edge where the wake slows the flow."""
    rel = xy / chord
    dist = np.linalg.norm(rel - [0.5, 0.0], axis=1)
    wake = (rel[:, 0] > 1.0) & (np.abs(rel[:, 1]) < 1.5)
    far = (dist >= min_dist) & ~wake
    if far.sum() < 3:
        raise ValueError(f"only {far.sum()} sensors are >= {min_dist} chords away outside the wake; "
                         "need at least 3 to estimate the free stream")
    speed = np.linalg.norm(uv[far], axis=1)
    alpha = np.degrees(np.median(np.arctan2(uv[far, 1], uv[far, 0])))
    return float(np.median(speed)), float(alpha), int(far.sum())


def shape_from_args(cfg: dict, airfoil: str | None, naca: list[float] | None):
    """(m, p, t, normalised shape code, outline, name) from a pool airfoil or NACA parameters."""
    if airfoil:
        af = {a.name: a for a in load_pool(cfg)}[airfoil]
        return af.m, af.p, af.t, np.array(af.shape_code, np.float32), af.outline(), airfoil
    m, p, t = naca
    box = np.array([C.CAMBER, C.CAMBER_POS, C.THICKNESS], float)
    code = ((np.array([m, p, t]) - box[:, 0]) / (box[:, 1] - box[:, 0])).astype(np.float32)
    if np.any(code < 0) or np.any(code > 1):
        print(f"warning: NACA ({m}, {p}, {t}) lies outside the training box {box.tolist()}")
    return m, p, t, code, AF.naca4(m, p, t), AF.naca_code(m, p, t)


def run_physical(args, cfg: dict, model, device, out, logger) -> None:
    df = pd.read_csv(args.sensors)
    xy, uv = df[["x", "y"]].to_numpy(float), df[["u", "v"]].to_numpy(float)
    nu = air_nu(args.temperature, args.pressure)
    u_inf, alpha_est, n_far = freestream_from_sensors(xy, uv, args.chord)
    alpha = args.aoa if args.aoa is not None else alpha_est
    re = u_inf * args.chord / nu
    logger.info("air at %.1f C, %.0f Pa: nu = %.4e m^2/s", args.temperature, args.pressure, nu)
    logger.info("free stream from %d far-field sensors: U_inf = %.4f m/s, alpha = %.2f deg%s",
                n_far, u_inf, alpha_est, "" if args.aoa is None else f" (using given alpha {args.aoa})")
    logger.info("Re = U_inf * c / nu = %.4f * %.4f / %.4e = %.1f", u_inf, args.chord, nu, re)
    if not 100 <= re <= 1000:
        logger.warning("Re %.0f is outside the trained range 100-1000; the reconstruction is extrapolation", re)

    m, p, t, code, outline, name = shape_from_args(cfg, args.airfoil, args.naca)
    case = Case(airfoil=name, airfoil_id=-1, batch=-1, aoa=float(alpha), re=float(re), split="external", path="",
                m=m, p=p, t=t, shape_code=code, outline=outline.astype(np.float32),
                sensor_xy=(xy / args.chord).astype(np.float32), sensor_uv=(uv / u_inf).astype(np.float32),
                sensor_std=(uv / u_inf).std(0).astype(np.float32))
    # nondimensional reconstruction on a regular grid around the airfoil
    gx, gy = np.meshgrid(np.linspace(-1, 3, 241), np.linspace(-1.5, 1.5, 181))
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    grid = grid[~AF.inside(grid, outline)]
    pred = predict(model, cfg, case, grid, device)
    fit = predict(model, cfg, case, case.sensor_xy, device)
    sensor_err = float(np.linalg.norm(np.stack([fit["u"], fit["v"]], 1) - case.sensor_uv) / np.linalg.norm(case.sensor_uv))
    np.savez_compressed(out / "physical_reconstruction.npz", x=grid[:, 0], y=grid[:, 1], u=pred["u"], v=pred["v"],
                        p=pred["p"], re=re, alpha=alpha, u_inf=u_inf, chord=args.chord, nu=nu,
                        note="nondimensional: multiply x, y by chord, u, v by U_inf, p by U_inf^2 (kinematic)")
    pd.DataFrame([{"source": str(args.sensors), "airfoil": name, "chord_m": args.chord, "temperature_C": args.temperature,
                   "pressure_Pa": args.pressure, "nu": nu, "U_inf": u_inf, "alpha_est": alpha_est, "alpha_used": alpha,
                   "re_est": re, "sensor_rel_err": sensor_err}]).to_csv(out / "re_estimates.csv", index=False)
    title = f"{name}, AoA {alpha:.1f}°, Re {re:.0f} (estimated)"
    for k in ("u", "v", "p"):
        plotting.plot_scalar_map(grid, pred[k], outline, f"PINN {k}, {title}", out / "plots" / f"physical_{k}.png",
                                 cmap="RdBu_r", sensors=case.sensor_xy)
    logger.info("Model reconstruction at Re %.0f: sensor misfit %.3f (relative). Saved to %s", re, sensor_err, out)


# ============================================================================ inverse mode
def objective(model, cfg: dict, case: Case, re: float, colloc: np.ndarray, device, pde_weight: float) -> tuple[float, float]:
    """(L_data, L_pde) of the trained model for this case if its Reynolds number were ``re``."""
    c = copy.copy(case)
    c.re = float(re)
    outline = torch.as_tensor(c.outline, dtype=torch.float32, device=device)
    part = {"re": c.re, "aoa": c.aoa, "cond": c.cond, "outline": outline}
    sb = build_batch([{**part, "xy": c.sensor_xy, "target": c.sensor_uv}], device, True)
    with torch.no_grad():
        u, v, _ = make_field_fn(model, sb, cfg["model"])(sb.xy)
        l_data = float(((torch.stack([u, v], 1) - sb.target) ** 2).mean())
    l_pde = 0.0
    if pde_weight > 0:
        ib = build_batch([{**part, "xy": colloc}], device, True).requires_grad_()
        r = ns_residuals(make_field_fn(model, ib, cfg["model"]), ib.xy, ib.re)
        l_pde = float(sum((r[k] ** 2).mean() for k in ("cont", "xmom", "ymom")).detach())
    return l_data, l_pde


def estimate_case(model, cfg: dict, case: Case, device, args, rng) -> dict:
    colloc = sample_interior(case.outline, DOMAIN, args.n_colloc, cfg["collocation"], case.aoa, rng)
    coarse = np.arange(args.re_min, args.re_max + 1e-9, args.re_step)
    rows = []
    for re in coarse:
        ld, lp = objective(model, cfg, case, re, colloc, device, args.pde_weight)
        rows.append((re, ld, lp, ld + args.pde_weight * lp))
    best = min(rows, key=lambda r: r[3])[0]
    fine = np.arange(max(args.re_min, best - args.re_step), min(args.re_max, best + args.re_step) + 1e-9, 1.0)
    for re in fine:
        ld, lp = objective(model, cfg, case, re, colloc, device, args.pde_weight)
        rows.append((re, ld, lp, ld + args.pde_weight * lp))
    curve = pd.DataFrame(rows, columns=["re", "L_data", "L_pde", "L_total"]).drop_duplicates("re").sort_values("re")
    re_est = float(curve.loc[curve.L_total.idxmin(), "re"])
    return {"re_est": re_est, "curve": curve}


def run_inverse(args, cfg: dict, model, device, out, logger) -> None:
    if args.airfoil:
        cases = select_cases(cfg, ["train", "val", "none"], airfoils=[args.airfoil],
                             aoa=[args.aoa] if args.aoa is not None else None, re=[args.re] if args.re else None,
                             noise_level=args.noise)
    else:
        cases = select_cases(cfg, args.split, max_cases=args.max_cases, seed=cfg["seed"], noise_level=args.noise)
    if not cases:
        raise SystemExit("no matching cases (test cases are not available here)")
    logger.info("Estimating Re for %d case(s), Re grid %g-%g step %g, PDE weight %g", len(cases), args.re_min,
                args.re_max, args.re_step, args.pde_weight)
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for i, case in enumerate(cases):
        res = estimate_case(model, cfg, case, device, args, rng)
        re_est = res["re_est"]
        fields = load_fields(cfg, case)
        idx = np.random.default_rng(0).choice(len(fields["x"]), min(20000, len(fields["x"])), replace=False)
        xy = np.stack([fields["x"][idx], fields["y"][idx]], 1).astype(np.float32)
        true = {k: fields[k][idx] for k in ("u", "v", "p")}
        est_case = copy.copy(case)
        est_case.re = re_est
        err_est = field_errors(predict(model, cfg, est_case, xy, device), true)
        err_true = field_errors(predict(model, cfg, case, xy, device), true)
        rows.append({"airfoil": case.airfoil, "split": case.split, "aoa": case.aoa, "re_true": case.re, "re_est": re_est,
                     "abs_err": abs(re_est - case.re), "rel_err": abs(re_est - case.re) / case.re,
                     "rel_l2_mean_est_re": err_est["rel_l2_mean"], "rel_l2_mean_true_re": err_true["rel_l2_mean"]})
        logger.info("[%d/%d] %s AoA %g: Re true %.0f, estimated %.0f | field error %.3f with estimated Re, %.3f with true Re",
                    i + 1, len(cases), case.airfoil, case.aoa, case.re, re_est, err_est["rel_l2_mean"], err_true["rel_l2_mean"])
        if i < args.plot_cases:
            plot_curve(res["curve"], case, re_est, out / "plots" / f"re_objective_{case.name}.png")
            full = np.stack([fields["x"], fields["y"]], 1).astype(np.float32)
            plotting.plot_field_compare(
                full, {k: fields[k] for k in ("u", "v", "p")},
                {f"PINN, true Re {case.re:.0f}": predict(model, cfg, case, full, device),
                 f"PINN, est. Re {re_est:.0f}": predict(model, cfg, est_case, full, device)},
                case.outline, f"{case.airfoil}, AoA {case.aoa:g}°, Re true {case.re:.0f} vs estimated {re_est:.0f}",
                out / "plots" / f"field_estimated_re_{case.name}.png")
    df = pd.DataFrame(rows)
    df.to_csv(out / "re_estimates.csv", index=False)
    logger.info("Re estimate over %d cases: mean abs error %.1f, median relative error %.1f%%, "
                "field error %.3f (estimated Re) vs %.3f (true Re)", len(df), df.abs_err.mean(),
                100 * df.rel_err.median(), df.rel_l2_mean_est_re.mean(), df.rel_l2_mean_true_re.mean())
    if len(df) > 1:
        plot_parity(df, out / "plots" / "re_true_vs_estimated.png")
    logger.info("Results in %s", out)


def plot_curve(curve: pd.DataFrame, case: Case, re_est: float, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for k, col in (("L_total", "k"), ("L_data", plotting.COLORS[0]), ("L_pde", plotting.COLORS[1])):
        if curve[k].gt(0).any():
            ax.semilogy(curve.re, curve[k], color=col, label=k, lw=2 if k == "L_total" else 1)
    ax.axvline(case.re, color="g", ls="--", label=f"true Re {case.re:.0f}")
    ax.axvline(re_est, color="r", ls=":", label=f"estimated Re {re_est:.0f}")
    ax.set_xlabel("Reynolds number given to the model")
    ax.set_ylabel("loss")
    ax.set_title(f"Re estimation, {case.airfoil}, AoA {case.aoa:g}°")
    ax.legend(fontsize=8)
    plotting._save(fig, path)


def plot_parity(df: pd.DataFrame, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df.re_true, df.re_est, s=14, c=plotting.COLORS[0])
    lo, hi = min(df.re_true.min(), df.re_est.min()), max(df.re_true.max(), df.re_est.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel("true Re")
    ax.set_ylabel("estimated Re")
    ax.set_title("Reynolds number from sensors: estimated vs true")
    plotting._save(fig, path)


# ============================================================================ CLI
@log_exceptions
def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("mode", choices=["physical", "inverse"])
    parser.add_argument("--run_id", required=True, help="trained conditioned model (its best.pt is used)")
    parser.add_argument("--aoa", type=float, default=None, help="angle of attack in degrees")
    parser.add_argument("--airfoil", default=None, help="pool airfoil name, e.g. afl_012")
    # physical
    parser.add_argument("--sensors", default=None, help="CSV with x, y, u, v in metres and m/s")
    parser.add_argument("--chord", type=float, default=None, help="chord length in metres")
    parser.add_argument("--temperature", type=float, default=20.0, help="air temperature in deg C")
    parser.add_argument("--pressure", type=float, default=101325.0, help="air pressure in Pa")
    parser.add_argument("--naca", type=float, nargs=3, default=None, metavar=("M", "P", "T"),
                        help="NACA 4-digit parameters as fractions, e.g. 0.02 0.4 0.12")
    # inverse
    parser.add_argument("--re", type=float, default=None, help="pick one case by its true Re")
    parser.add_argument("--split", nargs="*", default=["val"], help="train / val / none (never test)")
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--noise", type=float, default=None, help="sensor noise level (default: config)")
    parser.add_argument("--re_min", type=float, default=100.0)
    parser.add_argument("--re_max", type=float, default=1000.0)
    parser.add_argument("--re_step", type=float, default=10.0)
    parser.add_argument("--pde_weight", type=float, default=1.0, help="0 = fit the sensors only")
    parser.add_argument("--n_colloc", type=int, default=2000)
    parser.add_argument("--plot_cases", type=int, default=3)
    args = parser.parse_args()
    if "test" in args.split:
        raise SystemExit("test cases are reserved for src.evaluate")

    paths_cfg = config_from_args(args)
    rdirs = find_run(paths_cfg, args.run_id)
    cfg = load_config(rdirs["logs"] / "config.yaml")
    if cfg["training"]["mode"] != "conditioned":
        raise SystemExit("needs a conditioned model: Re is one of its inputs")
    seed_everything(cfg["seed"])
    _, _, logger = init_run(copy.deepcopy(cfg), f"estimate-re-{args.mode}", model="re",
                            parent_run_id=args.run_id, outputs=False)
    from src.train import load_model

    device = get_device(cfg)
    model, _ = load_model(cfg, rdirs["checkpoints"] / "best.pt", device)
    model.eval()
    out = rdirs["outputs"] / "re_estimation"
    (out / "plots").mkdir(parents=True, exist_ok=True)
    if args.mode == "physical":
        if not args.sensors or not args.chord or not (args.airfoil or args.naca):
            raise SystemExit("physical mode needs --sensors, --chord and --airfoil or --naca")
        run_physical(args, cfg, model, device, out, logger)
    else:
        run_inverse(args, cfg, model, device, out, logger)


if __name__ == "__main__":
    main()