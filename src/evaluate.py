"""Stage 8 test evaluation — run ONCE, at the very end. The only script allowed to load test cases.

    python -m src.evaluate --run_id <final_run_id> --baseline_run_id <baseline_run_id>
    # extra comparisons (E5 concat vs FiLM, E6 data-only):
    python -m src.evaluate --run_id <final> --extra_run_ids <concat_run> <data_only_run>

Evaluation splits (guide Stage 6):
  fit             training airfoils, training angles and Re (sample)
  heldout_angles  training airfoils at the held-out angles (2, 8 deg), training Re
  test_unseen     test airfoils at held-out Re inside the range (150 ... 900)
  test_extrap     test airfoils at Re = 1000 (extrapolation)
Each in zero-shot (frozen) and fine-tuned (2,000 iterations on the case's own sensors + physics) mode.
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd

from src import plotting
from src.cfd import RE_HELDOUT, RE_TRAIN
from src.config import add_config_args, config_from_args, load_config
from src.dataset import load_fields, select_cases
from src.logger import log_exceptions
from src.metrics import aoa_bin, evaluate_case, predict, surface_metrics
from src.utils import find_run, get_device, init_run, save_json, seed_everything


def eval_splits(cfg: dict) -> dict:
    dcfg, ecfg = cfg["data"], cfg["evaluate"]
    held = dcfg.get("heldout_aoa", [])
    extrap = [float(r) for r in ecfg.get("extrapolation_re", [])]
    test_re = list(RE_HELDOUT)
    mx = ecfg.get("max_cases_per_split")
    return {
        "fit": select_cases(cfg, "train", exclude_aoa=held, max_cases=int(ecfg["train_fit_sample"]), seed=cfg["seed"]),
        "heldout_angles": select_cases(cfg, "train", aoa=held, max_cases=mx, seed=cfg["seed"]) if held else [],
        "test_unseen": select_cases(cfg, "test", allow_test=True, re=[r for r in test_re if r not in extrap],
                                    max_cases=mx, seed=cfg["seed"]),
        "test_extrap": select_cases(cfg, "test", allow_test=True, re=extrap, max_cases=mx, seed=cfg["seed"]) if extrap else [],
    }


def evaluate_model(name: str, model, cfg: dict, splits: dict, modes: list[str], device, logger) -> pd.DataFrame:
    from src.train import finetune_case

    ecfg = cfg["evaluate"]
    rows = []
    for split, cases in splits.items():
        for mode in modes:
            t0 = time.time()
            for c in cases:
                m = model
                ft_time = 0.0
                if mode == "finetuned":
                    t1 = time.time()
                    m = finetune_case(model, cfg, c, int(ecfg["finetune_iterations"]), float(ecfg["finetune_lr"]), device)
                    ft_time = time.time() - t1
                r = evaluate_case(m, cfg, c, device, diagnostics=False, surface=True)
                r.update({"model": name, "mode": mode, "eval_split": split, "finetune_time_s": ft_time})
                rows.append(r)
            if cases:
                logger.info("%-10s %-10s %-15s %4d cases  rel L2 mean %.4f  (%.0fs)", name, mode, split, len(cases),
                            np.mean([r["rel_l2_mean"] for r in rows[-len(cases):]]), time.time() - t0)
    return pd.DataFrame(rows)


def decomposition(df: pd.DataFrame, train_re: list[float]) -> pd.DataFrame:
    """Split the test gap into 'new shape' and 'new Re': compare test-airfoil error at each test Re
    with training-airfoil (fit) error at the nearest training Re."""
    out = []
    for (model, mode), g in df.groupby(["model", "mode"]):
        fit = g[g.eval_split == "fit"].groupby("re").rel_l2_mean.mean()
        test = g[g.eval_split.str.startswith("test")].groupby("re").rel_l2_mean.mean()
        for re, err in test.items():
            near = min(train_re, key=lambda r: abs(r - re))
            base = fit.get(near, np.nan)
            out.append({"model": model, "mode": mode, "test_re": re, "nearest_train_re": near,
                        "test_airfoil_error": err, "train_airfoil_error_nearest_re": base,
                        "gap": err - base, "gap_ratio": err / base if base else np.nan})
    return pd.DataFrame(out)


@log_exceptions
def main() -> None:
    from src.train import load_model

    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--run_id", required=True, help="Final (conditioned) run")
    parser.add_argument("--baseline_run_id", default=None)
    parser.add_argument("--extra_run_ids", nargs="*", default=[])
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--force", action="store_true", help="Re-run although the test set was already evaluated")
    args = parser.parse_args()
    paths_cfg = config_from_args(args)

    fdirs = find_run(paths_cfg, args.run_id)
    cfg = load_config(fdirs["logs"] / "config.yaml")
    seed_everything(cfg["seed"])
    if cfg["training"]["mode"] != "conditioned":
        raise ValueError("Test evaluation needs a conditioned model (single-case PINNs only see their own case).")
    lock = fdirs["results"] / "TEST_EVALUATED.json"
    if lock.exists() and not args.force:
        raise RuntimeError(f"The test set was already evaluated for {args.run_id} ({lock}). "
                           "It is touched once; pass --force only if you know why.")
    _, _, logger = init_run(copy.deepcopy(cfg), "evaluate", model="eval", parent_run_id=args.run_id, outputs=False)
    if lock.exists():
        logger.warning("Re-evaluating the test set with --force")
    device = get_device(cfg)
    modes = args.modes or cfg["evaluate"]["modes"]
    out = fdirs["results"] / "test"
    plots = fdirs["plots"]
    out.mkdir(parents=True, exist_ok=True)

    models = {"final": (args.run_id, cfg)}
    if args.baseline_run_id:
        models["baseline"] = (args.baseline_run_id, None)
    for rid in args.extra_run_ids:
        models[rid.split("_", 2)[-1]] = (rid, None)

    splits = eval_splits(cfg)
    logger.info("Evaluation splits: %s", {k: len(v) for k, v in splits.items()})
    frames = []
    loaded = {}
    for name, (rid, mcfg) in models.items():
        d = find_run(paths_cfg, rid)
        mcfg = mcfg or load_config(d["logs"] / "config.yaml")
        if mcfg["training"]["mode"] != "conditioned":
            logger.warning("Skipping %s (%s): single-case model cannot be evaluated across test airfoils", name, rid)
            continue
        model, _ = load_model(mcfg, d["checkpoints"] / "best.pt", device)
        loaded[name] = (model, mcfg)
        frames.append(evaluate_model(name, model, mcfg, splits, modes, device, logger))
    df = pd.concat(frames, ignore_index=True)
    df["aoa_bin"] = df.aoa.map(aoa_bin)
    df.to_csv(out / "per_case_test.csv", index=False)

    keys = ["rel_l2_u", "rel_l2_v", "rel_l2_p", "rel_l2_vel", "rel_l2_mean", "pde_mean", "cont_abs_mean",
            "cp_err", "cl_err", "cd_err", "inference_time_s", "cfd_time_s", "finetune_time_s"]
    by_split = df.groupby(["model", "mode", "eval_split"])[keys].mean()
    by_re = df.groupby(["model", "mode", "eval_split", "re"])[["rel_l2_vel", "rel_l2_p", "rel_l2_mean"]].mean()
    by_aoa = df.groupby(["model", "mode", "aoa_bin"])[["rel_l2_vel", "rel_l2_p", "rel_l2_mean"]].mean()
    test = df[df.eval_split.str.startswith("test")]
    by_t = test.groupby(["model", "mode", pd.qcut(test.t, 4, duplicates="drop")], observed=True).rel_l2_mean.mean()
    by_m = test.groupby(["model", "mode", pd.qcut(test.m, 4, duplicates="drop")], observed=True).rel_l2_mean.mean()
    dec = decomposition(df, list(RE_TRAIN))
    for name, tab in (("summary_by_split", by_split), ("by_re", by_re), ("by_aoa_bin", by_aoa),
                      ("by_thickness", by_t), ("by_camber", by_m), ("gap_decomposition", dec)):
        tab.to_csv(out / f"{name}.csv")
    timing = {"mean_inference_s": float(df.inference_time_s.mean()), "mean_cfd_s": float(np.nanmean(df.cfd_time_s)),
              "speedup": float(np.nanmean(df.cfd_time_s) / max(df.inference_time_s.mean(), 1e-12))}

    lines = [f"# Test evaluation — `{args.run_id}`", "", f"Models: {', '.join(f'{k} (`{v[0]}`)' for k, v in models.items())}",
             f"Modes: {modes}", "", "## By evaluation split", "", by_split.to_markdown(floatfmt=".4g"), "",
             "## By Re", "", by_re.to_markdown(floatfmt=".4g"), "", "## By AoA bin", "", by_aoa.to_markdown(floatfmt=".4g"),
             "", "## Test airfoils by thickness", "", by_t.to_frame().to_markdown(floatfmt=".4g"), "",
             "## Test airfoils by camber", "", by_m.to_frame().to_markdown(floatfmt=".4g"), "",
             "## New shape vs new Re", "", dec.to_markdown(index=False, floatfmt=".4g"), "",
             "## Cost", "", f"Inference {timing['mean_inference_s']:.3f}s per case vs CFD {timing['mean_cfd_s']:.1f}s "
             f"(x{timing['speedup']:.0f}); fine-tuning adds {df[df['mode'] == 'finetuned'].finetune_time_s.mean() if (df['mode'] == 'finetuned').any() else 0:.1f}s."]
    (out / "test_report.md").write_text("\n".join(lines) + "\n")

    # ---- plots ----
    zs = df[df["mode"] == modes[0]]
    plotting.plot_by_re({f"{n} / {s}": g for (n, s), g in zs[zs.eval_split.str.startswith("test")].groupby(["model", "eval_split"])},
                        "rel_l2_mean", plots / "baseline_vs_final_by_re.png", f"Test error by Re ({modes[0]})")
    plotting.plot_parity({f"{n} / {m}": g for (n, m), g in test.groupby(["model", "mode"])}, plots / "cl_cd_parity.png")
    fin = test[(test.model == "final") & (test["mode"] == modes[0])]
    if len(fin):
        plotting.plot_error_by_shape(fin, "rel_l2_mean", plots / "error_by_shape.png")
    rng = np.random.default_rng(cfg["seed"])
    sample = splits["test_unseen"] + splits["test_extrap"]
    for idx in rng.choice(len(sample), min(int(cfg["evaluate"]["plot_cases"]), len(sample)), replace=False) if sample else []:
        c = sample[idx]
        f = load_fields(cfg, c)
        xy = np.stack([f["x"], f["y"]], 1).astype(np.float32)
        preds, cps = {}, {}
        for name in ("baseline", "final"):
            if name in loaded:
                m, mc = loaded[name]
                preds[name] = predict(m, mc, c, xy, device)
                cps[name] = surface_metrics(m, mc, c, f, device)["_cp"]
        title = f"{c.airfoil}, AoA {c.aoa:g}°, Re {c.re:g} (test)"
        plotting.plot_field_compare(xy, {k: f[k] for k in "uvp"}, preds, c.outline, title, plots / f"field_compare_{c.name}.png")
        plotting.plot_cp(cps, f"Surface C_p, {title}", plots / f"cp_distribution_{c.name}.png")

    save_json({"evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {k: v[0] for k, v in models.items()},
               "n_cases": {k: len(v) for k, v in splits.items()}, "timing": timing}, lock)
    logger.info("Test results in %s", out)


if __name__ == "__main__":
    main()
