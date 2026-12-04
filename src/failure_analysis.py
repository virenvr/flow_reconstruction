"""Stage 4 failure diagnosis.

Per-run analysis (baseline, then again after the final retraining):
    python -m src.failure_analysis --run_id <run_id> [--compare_to <baseline_run_id>]
Runs the selected checkpoint over every training case (plus validation for the generalization
gap), computes per-case errors and diagnostic signals, flags failure modes against the config
thresholds and writes ``outputs/<run_id>/failure_analysis/`` (per_case_errors.csv,
failure_modes.json, failure_report.md, plots/).

Failure curve (guide Stage 4 / experiment E2): baseline single-case PINNs on the representative
airfoils at 4 deg and 12 deg over Re = 100 ... 1000, and the Re where each fails (error > 10%):
    python -m src.failure_analysis --failure_curve --config configs/default.yaml [--seeds 1 2 3]
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd

from src import plotting
from src.config import add_config_args, config_from_args, load_config
from src.dataset import load_cases_table, select_cases
from src.geometry import pick_representative
from src.logger import log_exceptions
from src.metrics import evaluate_case, residuals
from src.mitigations import MODE_DESCRIPTIONS, candidates_for
from src.utils import find_run, get_device, init_run, load_json, save_json, seed_everything

# signal -> (failure mode, direction); direction +1: triggered when value > threshold
SIGNALS = {
    "re_error_ratio": ("high_re_failure", +1),
    "re_gen_gap": ("poor_re_generalization", +1),
    "aoa_error_ratio": ("hard_aoa", +1),
    "geometry_error_ratio": ("hard_geometry", +1),
    "grad_norm_ratio": ("gradient_pathology", +1),
    "ntk_condition": ("ntk_ill_conditioning", +1),
    "wall_error_ratio": ("localized_failure", +1),
    "high_freq_fraction": ("spectral_bias", +1),
    "bc_residual": ("bc_violation", +1),
    "sensor_overfit_ratio": ("sensor_overfitting", +1),
    "sensor_distance_ratio": ("under_observed", +1),
    "continuity_ratio": ("continuity_error", +1),
    "stall_improvement": ("optimizer_stall", -1),
}


# ============================================================================ signals
def compute_signals(df: pd.DataFrame, history: pd.DataFrame, run_dirs: dict, cfg: dict) -> dict[str, float | None]:
    tr = df[df.split.isin(["train", "none"])]
    va = df[df.split == "val"]
    m = "rel_l2_mean"
    sig: dict[str, float | None] = {k: None for k in SIGNALS}

    if tr.re.nunique() > 1:
        by_re = tr.groupby("re")[m].mean()
        sig["re_error_ratio"] = float(by_re.iloc[-1] / max(by_re.iloc[0], 1e-12))
    if len(va) and len(tr):
        sig["re_gen_gap"] = float((va[m].mean() - tr[m].mean()) / max(tr[m].mean(), 1e-12))
    if tr.aoa.nunique() > 2:
        by_aoa = tr.groupby("aoa")[m].mean()
        extreme = by_aoa.loc[[by_aoa.index.min(), by_aoa.index.max()]].max()
        sig["aoa_error_ratio"] = float(extreme / max(by_aoa.median(), 1e-12))
    if tr.airfoil.nunique() >= 4:
        geo = []
        for k in ("t", "m"):
            g = tr.groupby(pd.qcut(tr[k], 4, duplicates="drop"), observed=True)[m].mean()
            if len(g) > 1:
                geo.append(g.max() / max(g.min(), 1e-12))
        sig["geometry_error_ratio"] = float(max(geo)) if geo else None

    if "ratio_bc_pde" in history and history.ratio_bc_pde.notna().any():
        g = history[history.ratio_bc_pde.notna()]
        tail = g.tail(max(len(g) // 2, 1))
        r1, r2 = tail.ratio_bc_pde.mean(), tail.ratio_data_pde.mean()
        sig["grad_norm_ratio"] = float(max(r1, 1 / max(r1, 1e-30), r2, 1 / max(r2, 1e-30)))
    ntk_files = sorted(run_dirs["diagnostics"].glob("ntk_iter*.npz"), key=lambda p: int(p.stem[8:]))
    if ntk_files:
        ev = np.load(ntk_files[-1])["xmom"]
        pos = ev[ev > 1e-12 * ev[0]] if ev[0] > 0 else ev
        sig["ntk_condition"] = float(pos[0] / pos[-1]) if len(pos) else None

    for col, key in (("wall_error_ratio", "wall_error_ratio"), ("residual_high_freq", "high_freq_fraction"),
                     ("sensor_overfit_ratio", "sensor_overfit_ratio"),
                     ("sensor_distance_ratio", "sensor_distance_ratio")):
        if col in tr and tr[col].notna().any():
            sig[key] = float(tr[col].mean())
    bc_cols = [c for c in ("bc_farfield", "bc_outlet") if c in tr]
    if not cfg["model"].get("hard_bc", True):
        bc_cols.append("bc_wall")
    sig["bc_residual"] = float(tr[bc_cols].mean().sum()) if bc_cols else None
    mom = 0.5 * (tr.pde_xmom.mean() + tr.pde_ymom.mean())
    sig["continuity_ratio"] = float(tr.pde_cont.mean() / max(mom, 1e-30))

    adam = history[(history.get("phase") == "adam") & history.L_total.notna()] if "phase" in history else history
    if len(adam) > 5:
        cut = adam.iteration.max() * 0.8
        before = adam[adam.iteration <= cut].L_total.tail(3).mean()
        after = adam.L_total.tail(3).mean()
        sig["stall_improvement"] = float((before - after) / max(abs(before), 1e-30))
    return sig


def flag_modes(signals: dict, thresholds: dict) -> dict:
    modes = {}
    for key, (mode, direction) in SIGNALS.items():
        val, thr = signals.get(key), thresholds.get(key)
        thr = None if thr is None else float(thr)
        if val is None or thr is None or not np.isfinite(val):
            modes[mode] = {"signal": key, "value": val, "threshold": thr, "triggered": False,
                           "severity": 0.0, "note": "not measurable for this run"}
            continue
        trig = val > thr if direction > 0 else val < thr
        sev = val / thr if direction > 0 else thr / max(val, 1e-12)
        modes[mode] = {"signal": key, "value": val, "threshold": thr, "triggered": bool(trig),
                       "severity": float(sev), "description": MODE_DESCRIPTIONS.get(mode, "")}
    return modes


# ============================================================================ report
def write_report(path, run_id, df, modes, signals, conditioned, compare=None) -> None:
    m = "rel_l2_mean"
    lines = [f"# Failure analysis — `{run_id}`", ""]
    lines += ["## Overall", "", "| split | cases | rel L2 u | rel L2 v | rel L2 p | mean | PDE residual |",
              "|---|---|---|---|---|---|---|"]
    for split, g in df.groupby("split"):
        lines.append(f"| {split} | {len(g)} | {g.rel_l2_u.mean():.4f} | {g.rel_l2_v.mean():.4f} | "
                     f"{g.rel_l2_p.mean():.4f} | {g[m].mean():.4f} | {g.pde_mean.mean():.3e} |")
    lines += ["", "## Failure modes", "", "| mode | signal | value | threshold | triggered | severity |",
              "|---|---|---|---|---|---|"]
    for mode, v in sorted(modes.items(), key=lambda kv: -kv[1]["severity"]):
        val = "n/a" if v["value"] is None else f"{v['value']:.4g}"
        lines.append(f"| {mode} | {v['signal']} | {val} | {v['threshold']} | "
                     f"{'**yes**' if v['triggered'] else 'no'} | {v['severity']:.2f} |")
    trig = [k for k, v in modes.items() if v["triggered"]]
    lines += ["", "## Candidate mitigations for triggered modes", ""]
    if not trig:
        lines.append("No mode triggered at the configured thresholds.")
    for mode in sorted(trig, key=lambda k: -modes[k]["severity"]):
        cands = ", ".join(f"`{c.name}`" for c in candidates_for(mode, conditioned)) or "none registered"
        lines.append(f"- **{mode}** ({MODE_DESCRIPTIONS.get(mode, '')}): {cands}")
    if df.re.nunique() > 1:
        lines += ["", "## Error by Re", "", df.groupby(["split", "re"])[m].agg(["mean", "std", "count"]).to_markdown()]
    if df.aoa.nunique() > 1:
        lines += ["", "## Error by AoA", "", df.groupby("aoa")[m].agg(["mean", "std", "count"]).to_markdown()]
    k = max(1, int(np.ceil(len(df) * 0.05)))
    worst = df.sort_values(m, ascending=False).head(k)[["airfoil", "aoa", "re", "split", "rel_l2_u", "rel_l2_v", "rel_l2_p", m]]
    lines += ["", f"## Worst {k} cases", "", worst.to_markdown(index=False)]
    if compare is not None:
        lines += ["", f"## Compared with `{compare['run_id']}`", "", "| signal | before | after | change |", "|---|---|---|---|"]
        for key, (before, after) in compare["signals"].items():
            if before is None or after is None:
                continue
            lines.append(f"| {key} | {before:.4g} | {after:.4g} | {(after - before) / max(abs(before), 1e-12):+.1%} |")
        fixed = [md for md in compare["before_triggered"] if not modes.get(md, {}).get("triggered")]
        new = [md for md, v in modes.items() if v["triggered"] and md not in compare["before_triggered"]]
        lines += ["", f"- Modes fixed: {', '.join(fixed) or 'none'}", f"- New modes: {', '.join(new) or 'none'}"]
    path.write_text("\n".join(lines) + "\n")


# ============================================================================ per-run analysis
def analyse_run(base_cfg: dict, run_id: str, compare_to: str | None, max_cases: int | None, worst_k: float | None) -> None:
    from src.train import load_model

    rdirs = find_run(base_cfg, run_id)
    cfg = load_config(rdirs["logs"] / "config.yaml")
    conditioned = cfg["training"]["mode"] == "conditioned"
    _, ldirs, logger = init_run(copy.deepcopy(cfg), f"failure-analysis-{run_id[:15]}", model="fa",
                                parent_run_id=run_id, outputs=False)
    out = rdirs["failure_analysis"]
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    device = get_device(cfg)
    model, ckpt = load_model(cfg, rdirs["checkpoints"] / "best.pt", device)
    logger.info("Loaded %s (iteration %s)", rdirs["checkpoints"] / "best.pt", ckpt["iteration"])

    if conditioned:
        splits = ["train", "none"] if cfg["training"].get("use_random_re") else ["train"]
        cases = select_cases(cfg, splits, max_cases=max_cases, seed=cfg["seed"]) + \
            select_cases(cfg, "val", max_cases=max_cases, seed=cfg["seed"])
    else:
        from src.train import build_training_cases

        cases, _ = build_training_cases(cfg)
    logger.info("Evaluating %d cases", len(cases))
    rows = []
    for i, c in enumerate(cases):
        rows.append(evaluate_case(model, cfg, c, device, diagnostics=True, surface=True))
        if (i + 1) % 50 == 0:
            logger.info("  %d / %d", i + 1, len(cases))
    df = pd.DataFrame(rows)
    heldout = cfg["data"].get("heldout_aoa", []) if conditioned else []
    df["heldout_aoa"] = df.aoa.isin(heldout)
    df.to_csv(out / "per_case_errors.csv", index=False)

    history = pd.read_csv(rdirs["logs"] / "metrics.csv")
    signals = compute_signals(df, history, rdirs, cfg)
    modes = flag_modes(signals, cfg["failure_analysis"]["thresholds"])
    for mode, v in modes.items():
        if v["triggered"]:
            logger.info("TRIGGERED %-24s %s = %.4g (threshold %s)", mode, v["signal"], v["value"], v["threshold"])
    save_json({"run_id": run_id, "signals": signals, "modes": modes}, out / "failure_modes.json")

    compare = None
    if compare_to:
        prev = load_json(find_run(base_cfg, compare_to)["failure_analysis"] / "failure_modes.json")
        compare = {"run_id": compare_to, "before_triggered": [k for k, v in prev["modes"].items() if v["triggered"]],
                   "signals": {k: (prev["signals"].get(k), signals.get(k)) for k in signals}}
        tab = pd.DataFrame({k: {"before": b, "after": a} for k, (b, a) in compare["signals"].items()
                            if b is not None and a is not None and b > 0 and a > 0}).T
        if not tab.empty:
            plotting.plot_before_after(tab, plots / "failure_mode_before_after.png")
        save_json(compare, out / "comparison.json")
    write_report(out / "failure_report.md", run_id, df, modes, signals, conditioned, compare)

    # ---- plots ----
    plotting.plot_failure_analysis(df, plots, history)
    k_pct = worst_k if worst_k is not None else cfg["failure_analysis"]["worst_k_percent"]
    k = max(1, int(np.ceil(len(df) * k_pct / 100)))
    worst = df.sort_values("rel_l2_mean", ascending=False).head(min(k, 6))
    entries, wd_all, res_all, sd_all, err_all = [], [], [], [], []
    by_key = {(c.airfoil, c.aoa, c.re): c for c in cases}
    for _, r in worst.iterrows():
        c = by_key[(r.airfoil, r.aoa, r.re)]
        ev = evaluate_case(model, cfg, c, device, max_points=20000, diagnostics=True, keep_fields=True, surface=False)
        title = plotting._case_title(r)
        entries.append({"xy": ev["_xy"], "true": ev["_true"], "pred": ev["_pred"], "outline": c.outline, "title": title})
        plotting.plot_scalar_map(ev["_xy"], ev["_err"], c.outline, f"|velocity error|, {title}",
                                 plots / f"error_map_{c.name}.png", sensors=c.sensor_xy)
        rr = residuals(model, cfg, c, ev["_xy"], device)
        rmag = np.sqrt(rr["cont"] ** 2 + rr["xmom"] ** 2 + rr["ymom"] ** 2)
        plotting.plot_scalar_map(ev["_xy"], rmag, c.outline, f"PDE residual, {title}",
                                 plots / f"residual_map_{c.name}.png", log=True, sensors=c.sensor_xy)
        wd_all.append(ev["_wall_d"]); res_all.append(rmag); sd_all.append(ev["_sensor_d"]); err_all.append(ev["_err"])
    plotting.plot_worst_cases(entries, plots / "worst_cases.png")
    if wd_all:
        wd, rs = np.concatenate(wd_all), np.concatenate(res_all)
        plotting.plot_binned(wd, rs, "wall distance d / c", "RMS PDE residual",
                             "PDE residual vs wall distance (worst cases)", plots / "residual_vs_wall_distance.png", logx=True)
        plotting.plot_binned(wd, np.concatenate(err_all), "wall distance d / c", "RMS velocity error",
                             "Error vs wall distance (worst cases)", plots / "error_vs_wall_distance.png", logx=True)
        plotting.plot_binned(np.concatenate(sd_all), np.concatenate(err_all), "distance to nearest sensor / c",
                             "RMS velocity error", "Error vs sensor distance (worst cases)",
                             plots / "error_vs_sensor_distance.png")
    logger.info("Failure analysis written to %s", out)


# ============================================================================ failure curve
def failure_curve(cfg: dict, seeds: list[int], iterations: int | None, airfoils: list[str] | None) -> None:
    """Single-case baselines over Re. Training airfoils only exist at Re 100-800 and validation airfoils
    at 150-1000, so representatives are picked in each split of ``curve_splits`` and run at every Re
    their split has (plus random-Re airfoils when 'none' is listed). Never test airfoils."""
    from src import train

    fcfg = cfg["failure_analysis"]
    run_id, dirs, logger = init_run(copy.deepcopy(cfg), "failure-curve", model="fa")
    out = dirs["outputs"] / "failure_analysis"
    out.mkdir(parents=True, exist_ok=True)
    table = load_cases_table(cfg)
    splits = [s for s in fcfg.get("curve_splits", ["train", "val"]) if s != "test"]
    if airfoils is None:
        rep = fcfg.get("representative_airfoils", "auto")
        if rep == "auto":
            airfoils = [a for s in splits for a in pick_representative(table, s)]
        else:
            airfoils = list(rep)
    logger.info("Representative airfoils: %s", airfoils)
    rows = []
    for name in airfoils:
        mine = table[(table.airfoil == name) & table.split.isin(splits)]
        if mine.empty:
            logger.warning("%s: no non-test cases; skipped", name)
            continue
        for aoa in fcfg["curve_angles"]:
            res = sorted(mine[np.isclose(mine.aoa, aoa)].re.unique())
            want = fcfg.get("curve_re")
            if want:
                res = [r for r in res if any(np.isclose(r, w) for w in want)]
            if not res:
                logger.warning("%s: no runs at %g deg; skipped", name, aoa)
            for re in res:
                for seed in seeds:
                    rc = copy.deepcopy(cfg)
                    rc["training"]["mode"] = "single_case"
                    rc["model"]["conditioning"] = "none"
                    rc["training"]["single_case"] = {"airfoil": name, "aoa": float(aoa), "re": float(re)}
                    if iterations or fcfg.get("curve_iterations"):
                        rc["training"]["iterations"] = int(iterations or fcfg["curve_iterations"])
                    s = train.run(rc, f"curve-{name}-aoa{aoa:g}-Re{re:g}", parent_run_id=run_id, seed=seed)
                    rows.append({"airfoil": name, "split": mine.split.iloc[0], "aoa": aoa, "re": re, "seed": seed,
                                 "run_id": s["run_id"],
                                 **{k.replace("val_", ""): v for k, v in s.items() if k.startswith("val_")},
                                 "grad_ratio_bc_pde": s.get("grad_ratio_bc_pde"), "time_per_iter_ms": s["time_per_iter_ms"]})
                    pd.DataFrame(rows).to_csv(out / "failure_curve.csv", index=False)
    # restore the curve's own log handlers
    from src.logger import setup_logger

    logger = setup_logger(run_id, dirs["logs"])
    df = pd.DataFrame(rows)
    if df.empty:
        logger.error("No failure-curve runs were possible")
        return
    thr = float(fcfg["failure_error"])
    fail = {}
    for (aid, aoa), g in df.groupby(["airfoil", "aoa"]):
        mean = g.groupby("re")[["rel_l2_vel", "rel_l2_p", "rel_l2_mean"]].mean()
        over = mean[mean.rel_l2_vel > thr]
        fail[f"{aid}_aoa{aoa:g}"] = {"failure_re_velocity": float(over.index.min()) if len(over) else None,
                                       "failure_re_pressure": float(mean[mean.rel_l2_p > thr].index.min()) if (mean.rel_l2_p > thr).any() else None,
                                       "errors_by_re": mean.to_dict(orient="index")}
    save_json({"threshold": thr, "failure_re": fail}, out / "failure_re.json")
    plotting.plot_failure_curve(df, thr, out / "plots" / "error_vs_re_failure_curve.png")
    logger.info("Failure Re (velocity error > %.0f%%): %s", 100 * thr,
                {k: v["failure_re_velocity"] for k, v in fail.items()})
    logger.info("Failure curve written to %s", out)


# ============================================================================ CLI
@log_exceptions
def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--compare_to", default=None)
    parser.add_argument("--max_cases", type=int, default=None, help="Subsample cases per split")
    parser.add_argument("--worst_k", type=float, default=None, help="Worst-k percent to review")
    parser.add_argument("--failure_curve", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="*", default=[1])
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--airfoils", nargs="*", default=None, help="Airfoil names, e.g. afl_003 afl_041")
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg["seed"])
    if args.failure_curve:
        failure_curve(cfg, args.seeds, args.iterations, args.airfoils)
    elif args.run_id:
        analyse_run(cfg, args.run_id, args.compare_to, args.max_cases, args.worst_k)
    else:
        parser.error("give --run_id or --failure_curve")


if __name__ == "__main__":
    main()
