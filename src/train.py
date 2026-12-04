"""Training (Stages 3, 5, 6). One script for every variant; mitigations are config overrides.

    # Stage 3 baseline: one case (airfoil, angle, Re), SDF hard wall, sensors + physics
    python -m src.train --config configs/default.yaml --tag baseline \
        --set training.single_case.airfoil=afl_012 --set training.single_case.aoa=4 --set training.single_case.re=400

    # Stage 6: one model conditioned on shape, angle and Re
    python -m src.train --config configs/default.yaml --override configs/conditioned.yaml \
        --override configs/mitigations/<chosen>.yaml --tag final-<chosen> --parent_run_id <baseline_run_id>

Per run: ``logs/<run_id>/{run.log, config.yaml, metrics.csv, lineage.json, env.txt}`` and
``outputs/<run_id>/{checkpoints, plots, results, diagnostics}``.
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from src import plotting
from src.collocation import (rad_resample, rar_select, sample_boundaries, sample_interior,
                             sample_uniform, sample_wall)
from src.config import add_config_args, config_from_args
from src.cfd import DOMAIN, RE_HELDOUT, RE_TRAIN
from src.dataset import Case, CaseSampler, load_fields, select_cases, training_cases
from src.logger import MetricsLogger, get_logger, log_exceptions
from src.losses import LossWeighter, compute_losses, term_gradients
from src.metrics import evaluate_cases, ntk_spectrum, residuals, slice_errors, summarize
from src.models import build_model, count_parameters
from src.physics import PointBatch, build_batch
from src.utils import get_device, init_run, save_json, seed_everything


# ============================================================================ case state
@dataclass
class CaseState:
    case: Case
    outline_t: torch.Tensor
    interior: np.ndarray | None = None
    boundaries: dict | None = None
    wall: np.ndarray | None = None
    extra: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))


def _is_conditioned(cfg: dict) -> bool:
    return cfg["training"]["mode"] == "conditioned"


def build_training_cases(cfg: dict) -> tuple[list[Case], list[Case]]:
    """(training cases, validation cases). Never touches the test split."""
    tcfg = cfg["training"]
    if _is_conditioned(cfg):
        train = training_cases(cfg)
        val = select_cases(cfg, "val", max_cases=tcfg.get("val_max_cases"), seed=cfg["seed"])
        extra = [float(r) for r in tcfg.get("physics_extra_re", [])]
        if set(extra) & set(RE_HELDOUT):
            raise ValueError(f"physics_extra_re {extra} overlaps validation/test Re {list(RE_HELDOUT)}")
        if not train:
            raise RuntimeError("No training cases found")
        return train, val
    # Single case (Stages 3-5): any non-test case -- train, val or random-Re ('none') airfoils.
    sc = tcfg["single_case"]
    name = sc.get("airfoil")
    if name is None:
        name = select_cases(cfg, "train")[0].airfoil
    cases = select_cases(cfg, ["train", "val", "none"], airfoils=[name], re=[sc["re"]], aoa=[sc["aoa"]])
    if not cases:
        raise RuntimeError(
            f"No train/val/random-Re case for {name}, AoA {sc['aoa']}, Re {sc['re']}. Training airfoils "
            f"only have Re {list(RE_TRAIN)}; validation airfoils have {list(RE_HELDOUT)}.")
    # The score is the full CFD field of the same case (monitoring only; selection uses the training
    # loss unless select_by=val).
    return cases[:1], cases[:1]


def init_states(cases: list[Case], cfg: dict, rng, device) -> list[CaseState]:
    states = []
    for c in cases:
        st = CaseState(case=c, outline_t=torch.as_tensor(c.outline, dtype=torch.float32, device=device))
        if not _is_conditioned(cfg):
            resample_single(st, cfg, rng)
        states.append(st)
    return states


def resample_single(st: CaseState, cfg: dict, rng, residual_fn=None) -> None:
    ccfg, dom = cfg["collocation"], DOMAIN
    n = int(ccfg["n_interior"])
    if ccfg.get("adaptive") == "rad" and residual_fn is not None:
        pool = sample_interior(st.case.outline, dom, 4 * n, ccfg, st.case.aoa, rng)
        st.interior = rad_resample(pool, residual_fn(pool), n, ccfg["rad"]["k"], ccfg["rad"]["c"], rng)
    else:
        st.interior = sample_interior(st.case.outline, dom, n, ccfg, st.case.aoa, rng)
    st.boundaries = sample_boundaries(dom, int(ccfg["n_boundary"]), rng)
    st.wall = sample_wall(st.case.outline, int(ccfg["n_wall"]), rng)


def make_batches(states: list[CaseState], cfg: dict, rng, device) -> dict[str, PointBatch]:
    """PointBatches for sensors, interior, far field, outlet and wall over the given cases."""
    ccfg, tcfg, dom = cfg["collocation"], cfg["training"], DOMAIN
    cond = _is_conditioned(cfg)
    parts = {k: [] for k in ("sensors", "interior", "farfield", "outlet", "wall")}
    for st in states:
        c = st.case
        base = {"re": c.re, "aoa": c.aoa, "cond": c.cond, "outline": st.outline_t}
        if cond:
            interior = sample_interior(c.outline, dom, int(ccfg["n_interior_per_case"]), ccfg, c.aoa, rng)
            bnd = sample_boundaries(dom, int(ccfg["n_boundary_per_case"]), rng)
            wall = sample_wall(c.outline, int(ccfg["n_wall_per_case"]), rng)
        else:
            interior, bnd, wall = st.interior, st.boundaries, st.wall
        if len(st.extra):
            interior = np.concatenate([interior, st.extra])
        parts["interior"].append({**base, "xy": interior})
        for re_x in tcfg.get("physics_extra_re", []) if cond else []:
            xy = sample_interior(c.outline, dom, int(ccfg["n_interior_per_case"]) // 2, ccfg, c.aoa, rng)
            cnd = c.cond.copy()
            cnd[4] = float(re_x) / 1000.0
            parts["interior"].append({**base, "re": float(re_x), "cond": cnd, "xy": xy})

        sxy, suv = c.sensor_xy, c.sensor_uv.copy()
        if tcfg.get("sensor_noise_aug", 0) > 0:
            suv = suv + rng.normal(0, 1, suv.shape) * tcfg["sensor_noise_aug"] * c.sensor_std
        if tcfg.get("sensor_dropout", 0) > 0:
            keep = rng.uniform(size=len(sxy)) >= tcfg["sensor_dropout"]
            if keep.sum() == 0:
                keep[rng.integers(len(sxy))] = True
            sxy, suv = sxy[keep], suv[keep]
        parts["sensors"].append({**base, "xy": sxy, "target": suv})
        parts["farfield"].append({**base, "xy": np.concatenate([bnd["inlet"], bnd["top"], bnd["bottom"]])})
        parts["outlet"].append({**base, "xy": bnd["outlet"]})
        parts["wall"].append({**base, "xy": wall})
    return {k: build_batch(v, device, cond) for k, v in parts.items()}


def batch_to(batch: PointBatch, dtype) -> PointBatch:
    return PointBatch(xy=batch.xy.detach().to(dtype), re=batch.re.to(dtype), alpha=batch.alpha.to(dtype),
                      cond=None if batch.cond is None else batch.cond.to(dtype),
                      groups=[(s, e, o.to(dtype)) for s, e, o in batch.groups],
                      target=None if batch.target is None else batch.target.to(dtype))


# ============================================================================ checkpoints
def save_checkpoint(path, model, cfg, iteration, metrics) -> None:
    torch.save({"model": model.state_dict(), "config": cfg, "iteration": iteration, "metrics": metrics}, path)


def load_model(cfg: dict, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


# ============================================================================ validation
def validate(model, cfg, val_cases, device) -> tuple[dict, pd.DataFrame]:
    tcfg = cfg["training"]
    df = evaluate_cases(model, cfg, val_cases, device, max_points=tcfg.get("val_max_points"), surface=False)
    return summarize(df, "val_"), df


def run_ntk(model, cfg, case, device, it, dirs, logger) -> None:
    try:
        spec = ntk_spectrum(model, cfg, case, device, int(cfg["diagnostics"]["ntk_points"]))
        np.savez(dirs["diagnostics"] / f"ntk_iter{it}.npz", **spec)
        ev = spec["xmom"]
        cond = float(ev[0] / max(ev[ev > 0][-1], 1e-30)) if (ev > 0).any() else float("inf")
        logger.info("NTK @ %d: lambda_max %.3e, condition %.3e", it, ev[0], cond)
    except RuntimeError as exc:   # e.g. out of memory for large networks
        logger.warning("NTK spectrum at iteration %d failed: %s", it, exc)


# ============================================================================ main loop
def run(cfg: dict, tag: str, parent_run_id: str | None = None, seed: int | None = None,
        run_id: str | None = None, extra_lineage: dict | None = None) -> dict:
    """Train one model. Returns a summary dict (used by pilot.py)."""
    cfg = copy.deepcopy(cfg)
    if seed is not None:
        cfg["seed"] = int(seed)
    seed_everything(cfg["seed"])
    run_id, dirs, logger = init_run(cfg, tag, model="pinn", parent_run_id=parent_run_id, seed=seed,
                                    run_id=run_id, extra_lineage=extra_lineage)
    tcfg, ccfg = cfg["training"], cfg["collocation"]
    if tcfg.get("num_threads"):
        torch.set_num_threads(int(tcfg["num_threads"]))
    device = get_device(cfg)
    rng = np.random.default_rng(cfg["seed"])
    conditioned = _is_conditioned(cfg)

    train_cases, val_cases = build_training_cases(cfg)
    logger.info("Mode %s: %d training cases, %d validation cases, device %s", tcfg["mode"],
                len(train_cases), len(val_cases), device)
    if not conditioned:
        logger.info("Single case: %s", train_cases[0].name)

    model = build_model(cfg).to(device)
    logger.info("Model: %d parameters (%s, output=%s, hard_bc=%s, fourier=%s)", count_parameters(model),
                cfg["model"]["conditioning"], cfg["model"]["output"], cfg["model"]["hard_bc"],
                cfg["model"]["fourier_features"]["enabled"])
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))
    dec = tcfg.get("lr_decay", {}) or {}
    gamma = float(dec.get("rate", 1.0)) ** (1.0 / max(int(dec.get("every", 1)), 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    weighter = LossWeighter(cfg, device)
    metrics_log = MetricsLogger(dirs["logs"] / "metrics.csv")
    states = init_states(train_cases, cfg, rng, device)
    sampler = CaseSampler(train_cases, cfg, rng) if conditioned else None

    iters = int(tcfg["iterations"])
    select_by = tcfg.get("select_by", "auto")
    if select_by == "auto":
        select_by = "val" if conditioned else "train_loss"
    best, best_it, bad_checks = math.inf, -1, 0
    patience = int(tcfg.get("early_stopping_patience", 0))
    ntk_at = [iters if i == -1 else int(i) for i in cfg["diagnostics"].get("ntk_at", [])]
    ntk_case = train_cases[0]
    loss_trace: list[tuple[int, float]] = []
    t_start = time.time()
    t_iter = 0.0
    it = 0

    def residual_fn_for(st):
        return lambda pts: np.sqrt(sum(v**2 for v in residuals(model, cfg, st.case, pts, device).values()))

    for it in range(iters):
        if it in ntk_at:
            run_ntk(model, cfg, ntk_case, device, it, dirs, logger)
        t0 = time.perf_counter()

        # --- collocation maintenance (single case) ---
        if not conditioned and it > 0 and ccfg.get("resample_every") and it % int(ccfg["resample_every"]) == 0:
            for st in states:
                resample_single(st, cfg, rng, residual_fn_for(st) if ccfg.get("adaptive") == "rad" else None)
        if ccfg.get("adaptive") == "rar" and it > 0 and it % int(ccfg["rar"]["every"]) == 0:
            targets = states if not conditioned else [states[i] for i in rng.choice(len(states), min(8, len(states)), replace=False)]
            for st in targets:
                pool = sample_uniform(st.case.outline, DOMAIN, int(ccfg["rar"]["pool"]), rng)
                n_add = int(ccfg["rar"]["n_add"]) if not conditioned else max(int(ccfg["rar"]["n_add"]) // 10, 10)
                new = rar_select(pool, residual_fn_for(st)(pool), n_add)
                st.extra = np.concatenate([st.extra, new])[-int(ccfg["rar"]["max_extra"]):]

        # --- step ---
        batch_states = states if not conditioned else [
            states[i] for i in sampler.sample_indices(int(tcfg["batch_cases"]), it, iters)]
        batches = make_batches(batch_states, cfg, rng, device)
        losses = compute_losses(model, batches, cfg)
        if weighter.needs_update(it):
            weighter.update(model, losses)
        grad_stats = None
        if tcfg.get("grad_norm_every") and it % int(tcfg["grad_norm_every"]) == 0:
            grad_stats = term_gradients(model, losses)
        total = weighter.total(losses)
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        weighter.ascent_step()
        sched.step()
        t_iter += time.perf_counter() - t0
        loss_trace.append((it, float(total.detach())))

        # --- logging ---
        if it % int(tcfg["log_every"]) == 0 or grad_stats is not None or it == iters - 1:
            row = {"iteration": it, "phase": "adam", "lr": sched.get_last_lr()[0], "L_total": float(total.detach()),
                   "L_data": float(losses["data"].detach()), "L_pde": float(losses["pde"].detach()), "L_bc": float(losses["bc"].detach()),
                   "L_pde_cont": float(losses["pde_cont"].detach()), "L_pde_xmom": float(losses["pde_xmom"].detach()),
                   "L_pde_ymom": float(losses["pde_ymom"].detach()), "L_bc_farfield": float(losses["bc_farfield"].detach()),
                   "L_bc_outlet": float(losses["bc_outlet"].detach()),
                   "L_bc_wall": float(losses["bc_wall"].detach()) if "bc_wall" in losses else np.nan,
                   "n_colloc": len(batches["interior"]), "n_extra": int(sum(len(s.extra) for s in states)),
                   "elapsed_s": round(time.time() - t_start, 2)}
            row.update({f"lambda_{k}": v for k, v in weighter.current().items()})
            if grad_stats is not None:
                for k, s in grad_stats.items():
                    row[f"gradnorm_{k}"] = s["norm"]
                row["ratio_bc_pde"] = grad_stats["bc"]["norm"] / max(grad_stats["pde"]["norm"], 1e-30)
                row["ratio_data_pde"] = grad_stats["data"]["norm"] / max(grad_stats["pde"]["norm"], 1e-30)

            # --- validation / checkpointing ---
            if it % int(tcfg["val_every"]) == 0 or it == iters - 1:
                vsum, _ = validate(model, cfg, val_cases, device)
                row.update(vsum)
                score = vsum["val_rel_l2_mean"] if select_by == "val" else float(np.mean([l for _, l in loss_trace[-int(tcfg["log_every"]):]]))
                if score < best:
                    best, best_it, bad_checks = score, it, 0
                    save_checkpoint(dirs["checkpoints"] / "best.pt", model, cfg, it, vsum)
                else:
                    bad_checks += 1
                logger.info("it %6d | L %.3e (data %.2e pde %.2e bc %.2e) | val relL2 %.4f (u %.4f v %.4f p %.4f) | %.1fs",
                            it, row["L_total"], row["L_data"], row["L_pde"], row["L_bc"], vsum["val_rel_l2_mean"],
                            vsum["val_rel_l2_u"], vsum["val_rel_l2_v"], vsum["val_rel_l2_p"], row["elapsed_s"])
            metrics_log.log(row)
            if select_by == "val" and patience and bad_checks >= patience:
                logger.info("Early stopping at iteration %d (best %d)", it, best_it)
                break
    adam_iters = it + 1
    time_per_iter = t_iter / max(adam_iters, 1)

    # --- optional L-BFGS fine-tuning (fixed collocation) ---
    if tcfg.get("lbfgs_finetune") and int(tcfg.get("lbfgs_iterations", 0)) > 0:
        model = lbfgs_phase(model, states, cfg, rng, device, weighter, metrics_log, adam_iters, logger)
        vsum, _ = validate(model, cfg, val_cases, device)
        score = vsum["val_rel_l2_mean"] if select_by == "val" else metrics_log.rows[-1]["L_total"]
        if select_by == "train_loss" or score < best:
            best, best_it = score, adam_iters + int(tcfg["lbfgs_iterations"])
            save_checkpoint(dirs["checkpoints"] / "best.pt", model, cfg, best_it, vsum)
    if (iters - 1) in ntk_at or iters in ntk_at:
        run_ntk(model, cfg, ntk_case, device, iters, dirs, logger)
    save_checkpoint(dirs["checkpoints"] / "last.pt", model, cfg, adam_iters, {})

    # --- final evaluation with the selected checkpoint ---
    model, _ = load_model(cfg, dirs["checkpoints"] / "best.pt", device)
    final_df = evaluate_cases(model, cfg, val_cases, device, max_points=None if not conditioned else tcfg.get("val_max_points"),
                              diagnostics=True, surface=True)
    final_df.to_csv(dirs["results"] / "final_val_per_case.csv", index=False)
    summary = summarize(final_df, "val_")
    summary.update(slice_errors(final_df))
    hist = pd.DataFrame(metrics_log.rows)
    summary.update(training_signals(hist, adam_iters))
    summary.update({"run_id": run_id, "best_iteration": best_it, "adam_iterations": adam_iters,
                    "time_per_iter_ms": 1000 * time_per_iter, "wall_time_s": time.time() - t_start,
                    "select_by": select_by, "n_train_cases": len(train_cases), "n_val_cases": len(val_cases)})
    save_json(summary, dirs["results"] / "final_metrics.json")
    logger.info("Final (%s checkpoint @ %d): val relL2 mean %.4f | u %.4f v %.4f p %.4f | PDE %.3e",
                select_by, best_it, summary["val_rel_l2_mean"], summary["val_rel_l2_u"], summary["val_rel_l2_v"],
                summary["val_rel_l2_p"], summary["val_pde_mean"])

    # --- plots ---
    plotting.plot_training(dirs["logs"] / "metrics.csv", dirs["plots"], f"({run_id})")
    plot_final_fields(model, cfg, val_cases[: (1 if not conditioned else 2)], device, dirs["plots"])
    spectra = {}
    for f in sorted(dirs["diagnostics"].glob("ntk_iter*.npz")):
        spectra[int(f.stem.replace("ntk_iter", ""))] = np.load(f)["xmom"]
    if spectra:
        plotting.plot_ntk(spectra, f"Empirical NTK spectrum, x-momentum residual ({ntk_case.name})",
                          dirs["plots"] / "ntk_spectrum.png")
    summary["dirs"] = {k: str(v) for k, v in dirs.items()}
    return summary


def training_signals(hist: pd.DataFrame, adam_iters: int) -> dict:
    """Signals from the training history used by failure analysis and the pilot."""
    out = {}
    if "ratio_bc_pde" in hist and hist.ratio_bc_pde.notna().any():
        g = hist[hist.ratio_bc_pde.notna()]
        tail = g.tail(max(len(g) // 2, 1))
        out["grad_ratio_bc_pde"] = float(tail.ratio_bc_pde.mean())
        out["grad_ratio_data_pde"] = float(tail.ratio_data_pde.mean())
        out["grad_norm_ratio"] = float(max(
            np.max([tail.ratio_bc_pde.mean(), 1 / max(tail.ratio_bc_pde.mean(), 1e-30)]),
            np.max([tail.ratio_data_pde.mean(), 1 / max(tail.ratio_data_pde.mean(), 1e-30)])))
    adam = hist[(hist.phase == "adam") & hist.L_total.notna()] if "phase" in hist else hist
    if len(adam) > 5:
        cut = adam.iteration.max() * 0.8
        before = adam[adam.iteration <= cut].L_total.tail(3).mean()
        after = adam.L_total.tail(3).mean()
        out["stall_improvement"] = float((before - after) / max(abs(before), 1e-30))
    return out


def lbfgs_phase(model, states, cfg, rng, device, weighter, metrics_log, start_it, logger):
    tcfg = cfg["training"]
    use64 = bool(tcfg.get("lbfgs_float64"))
    if use64 and device.type == "mps":
        logger.warning("MPS has no float64: L-BFGS runs in float32")
        use64 = False
    dtype = torch.float64 if use64 else torch.float32
    model = model.to(dtype)
    sub = states if len(states) <= int(tcfg["batch_cases"]) else [states[i] for i in rng.choice(len(states), int(tcfg["batch_cases"]), replace=False)]
    batches = {k: batch_to(b, dtype) for k, b in make_batches(sub, cfg, rng, device).items()}
    w = {k: float(v) for k, v in weighter.current().items()}
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=int(tcfg["lbfgs_iterations"]),
                            history_size=50, tolerance_grad=1e-12, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")
    state = {"n": 0, "last": None}

    def closure():
        opt.zero_grad(set_to_none=True)
        losses = compute_losses(model, batches, cfg)
        total = sum(w[k] * losses[k] for k in ("data", "pde", "bc"))
        total.backward()
        state["n"] += 1
        state["last"] = losses
        if state["n"] % int(tcfg["log_every"]) == 0:
            metrics_log.log({"iteration": start_it + state["n"], "phase": "lbfgs", "L_total": float(total.detach()),
                             "L_data": float(losses["data"].detach()), "L_pde": float(losses["pde"].detach()), "L_bc": float(losses["bc"].detach()),
                             "L_pde_cont": float(losses["pde_cont"].detach()), "L_pde_xmom": float(losses["pde_xmom"].detach()),
                             "L_pde_ymom": float(losses["pde_ymom"].detach()),
                             **{f"lambda_{k}": v for k, v in w.items()}})
        return total

    logger.info("L-BFGS fine-tuning: up to %d iterations (%s)", tcfg["lbfgs_iterations"], dtype)
    t0 = time.time()
    opt.step(closure)
    l = state["last"]
    if l is not None:
        metrics_log.log({"iteration": start_it + state["n"], "phase": "lbfgs",
                         "L_total": float(sum(w[k] * l[k] for k in ("data", "pde", "bc"))),
                         "L_data": float(l["data"].detach()), "L_pde": float(l["pde"].detach()), "L_bc": float(l["bc"].detach())})
    logger.info("L-BFGS done: %d evaluations in %.1fs", state["n"], time.time() - t0)
    return model.to(torch.float32)


def plot_final_fields(model, cfg, cases, device, out) -> None:
    from src.metrics import predict, surface_metrics

    for c in cases:
        f = load_fields(cfg, c)
        xy = np.stack([f["x"], f["y"]], 1).astype(np.float32)
        pred = predict(model, cfg, c, xy, device)
        title = f"{c.airfoil}, AoA {c.aoa:g}°, Re {c.re:g}"
        plotting.plot_field_compare(xy, {k: f[k] for k in "uvp"}, {"PINN": pred}, c.outline, title,
                                    out / f"field_compare_{c.name}.png")
        res = residuals(model, cfg, c, xy, device)
        plotting.plot_scalar_map(xy, np.sqrt(res["xmom"] ** 2 + res["ymom"] ** 2 + res["cont"] ** 2), c.outline,
                                 f"PDE residual magnitude, {title}", out / f"residual_map_{c.name}.png",
                                 log=True, sensors=c.sensor_xy)
        sm = surface_metrics(model, cfg, c, f, device)
        plotting.plot_cp({"PINN": sm["_cp"]}, f"Surface C_p, {title}", out / f"cp_distribution_{c.name}.png")


# ============================================================================ fine-tuning (evaluate)
def finetune_case(model, cfg: dict, case: Case, iterations: int, lr: float, device, seed: int = 0):
    """Copy of ``model`` trained for ``iterations`` on one case's sensors + physics (Stage 6
    'fine-tuned' mode). Uses the case's own sensors only -- never its dense CFD field."""
    m = copy.deepcopy(model)
    m.train()
    rng = np.random.default_rng(seed)
    fcfg = copy.deepcopy(cfg)
    fcfg["collocation"]["n_interior"] = max(int(cfg["collocation"]["n_interior_per_case"]) * 10, 2000)
    fcfg["collocation"]["n_boundary"] = 200
    fcfg["collocation"]["n_wall"] = 200
    st = CaseState(case=case, outline_t=torch.as_tensor(case.outline, dtype=torch.float32, device=device))
    single_cfg = copy.deepcopy(fcfg)
    single_cfg["training"]["mode"] = "single_case"   # collocation handling only; model stays conditioned
    resample_single(st, single_cfg, rng)
    weighter = LossWeighter(fcfg, device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for it in range(iterations):
        if it > 0 and it % 500 == 0:
            resample_single(st, single_cfg, rng)
        batches = make_batches([st], single_cfg, rng, device)
        # make_batches with single_case mode builds no cond; rebuild with cond for conditioned models
        if _is_conditioned(cfg):
            for b in batches.values():
                b.cond = torch.as_tensor(case.cond, device=device).expand(len(b), -1)
        losses = compute_losses(m, batches, fcfg)
        total = weighter.total(losses)
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    return m


# ============================================================================ CLI
@log_exceptions
def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--tag", default=None)
    parser.add_argument("--parent_run_id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--budget_fraction", type=float, default=None, help="Scale training.iterations")
    args = parser.parse_args()
    cfg = config_from_args(args)
    if args.budget_fraction:
        cfg["training"]["iterations"] = max(1, int(cfg["training"]["iterations"] * args.budget_fraction))
    tag = args.tag or cfg.get("experiment_tag", "baseline")
    summary = run(cfg, tag, args.parent_run_id, args.seed, args.run_id)
    get_logger().info("Run finished: %s", summary["run_id"])


if __name__ == "__main__":
    main()
