"""Stage 5 pilot review / fix ablation: short runs of each candidate mitigation against a control
(the baseline config at the same reduced budget), several seeds each, scored on validation only.

    python -m src.pilot --baseline_run_id <baseline_run_id>                 # candidates for triggered modes
    python -m src.pilot --baseline_run_id <id> --candidates guide           # the guide's five-fix ablation
    python -m src.pilot --baseline_run_id <id> --candidates rar fourier_features

Writes ``outputs/<baseline_run_id>/pilot/`` (pilot_runs.csv, pilot_summary.csv,
contribution_matrix.csv, decision.md, chosen_override.yaml, plots/).
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd

from src import plotting
from src.config import add_config_args, config_from_args, deep_merge, load_config, save_config
from src.logger import log_exceptions, setup_logger
from src.mitigations import CANDIDATES, GUIDE_FIXES, Candidate, check_registry, combine, select_candidates
from src.utils import PROJECT_ROOT, find_run, init_run, load_json, save_json

SIGNAL_COLUMNS = ["val_rel_l2_mean", "val_rel_l2_u", "val_rel_l2_v", "val_rel_l2_p", "val_pde_mean",
                  "val_cont_abs_mean", "grad_norm_ratio", "val_wall_error_ratio", "val_error_high_freq",
                  "val_residual_high_freq", "val_bc_farfield", "val_bc_wall", "val_sensor_overfit_ratio",
                  "val_cp_err", "stall_improvement"]


def pilot_config(base: dict, override: dict, budget: float, baseline_dirs: dict) -> dict:
    cfg = deep_merge(base, override)
    t = cfg["training"]
    t["iterations"] = max(1, int(base["training"]["iterations"] * budget))
    if t.get("lbfgs_iterations"):
        t["lbfgs_iterations"] = max(1, int(t["lbfgs_iterations"] * budget))
    for k in ("val_every", "grad_norm_every"):
        if t.get(k):
            t[k] = max(1, min(int(t[k]), t["iterations"] // 4 or 1))
    # keep periodic schedules active inside the shortened budget
    q = max(1, t["iterations"] // 4)
    lc, cc = cfg["loss"], cfg["collocation"]
    lc["weighting_every"] = max(1, min(int(lc.get("weighting_every", q)), q))
    cc["rar"]["every"] = max(1, min(int(cc["rar"]["every"]), q))
    if cc.get("resample_every"):
        cc["resample_every"] = max(1, min(int(cc["resample_every"]), q))
    if t.get("case_sampling") == "hard_case" and not t.get("hard_case_file"):
        t["hard_case_file"] = str(baseline_dirs["failure_analysis"] / "per_case_errors.csv")
    nt = cfg["diagnostics"].get("ntk_at", [])
    cfg["diagnostics"]["ntk_at"] = [i for i in nt if i == -1 or i < t["iterations"]]
    return cfg


def run_variant(name: str, cfg: dict, seeds: list[int], baseline_id: str, log_ctx) -> list[dict]:
    from src import train

    rows = []
    for s in seeds:
        summ = train.run(cfg, f"pilot-{name}", parent_run_id=baseline_id, seed=s,
                         extra_lineage={"pilot_candidate": name})
        log_ctx()
        rows.append({"candidate": name, "seed": s, **{k: v for k, v in summ.items() if k != "dirs"}})
    return rows


def summarise(runs: pd.DataFrame, primary: str) -> pd.DataFrame:
    num = runs.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    g = num.groupby(runs.candidate)
    out = g.mean().add_suffix("_mean").join(g.std().fillna(0).add_suffix("_std"))
    out = out.reset_index().rename(columns={"index": "candidate"})
    if "candidate" not in out:
        out.insert(0, "candidate", g.mean().index)
    out["time_per_iter_ms"] = out.get("time_per_iter_ms_mean", np.nan)
    return out


def score(summary: pd.DataFrame, cands: dict[str, list[Candidate]], primary: str, max_deg: float) -> pd.DataFrame:
    ctrl = summary[summary.candidate == "control"].iloc[0]
    slice_cols = [c[:-5] for c in summary.columns if c.endswith("_mean") and (c.startswith("re_") or c.startswith("aoa_"))]
    rows = []
    for _, r in summary.iterrows():
        if r.candidate == "control":
            continue
        d_primary = r[f"{primary}_mean"] - ctrl[f"{primary}_mean"]
        tgt_metrics = sorted({c.target_metric for c in cands[r.candidate]})
        tgt = {}
        for tm in tgt_metrics:
            if f"{tm}_mean" in r and np.isfinite(r[f"{tm}_mean"]) and np.isfinite(ctrl.get(f"{tm}_mean", np.nan)):
                tgt[tm] = (r[f"{tm}_mean"] - ctrl[f"{tm}_mean"]) / max(abs(ctrl[f"{tm}_mean"]), 1e-12)
        pde_ok = r["val_pde_mean_mean"] <= ctrl["val_pde_mean_mean"] + ctrl["val_pde_mean_std"] + 1e-12
        worst_slice, worst_name = 0.0, ""
        for sc in slice_cols:
            if f"{sc}_mean" in r and np.isfinite(r[f"{sc}_mean"]):
                deg = (r[f"{sc}_mean"] - ctrl[f"{sc}_mean"]) / max(ctrl[f"{sc}_mean"], 1e-12)
                if deg > worst_slice:
                    worst_slice, worst_name = deg, sc
        guard_ok = worst_slice <= max_deg
        signif = -d_primary > ctrl[f"{primary}_std"]
        rows.append({"candidate": r.candidate, "primary_mean": r[f"{primary}_mean"], "primary_std": r[f"{primary}_std"],
                     "delta_primary": d_primary, "delta_primary_rel": d_primary / max(ctrl[f"{primary}_mean"], 1e-12),
                     "targeted": "; ".join(f"{k} {v:+.1%}" for k, v in tgt.items()),
                     "targeted_mean_rel": float(np.mean(list(tgt.values()))) if tgt else np.nan,
                     "pde_ok": bool(pde_ok), "worst_slice": worst_name, "worst_slice_degradation": worst_slice,
                     "guardrail_ok": bool(guard_ok), "significant": bool(signif),
                     "time_per_iter_ms": r["time_per_iter_ms"],
                     "passes": bool(d_primary < 0 and pde_ok and guard_ok and signif)})
    df = pd.DataFrame(rows)
    return df.sort_values(["passes", "primary_mean", "time_per_iter_ms"], ascending=[False, True, True])


def contribution_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    ctrl = summary[summary.candidate == "control"].iloc[0]
    cols = [c for c in SIGNAL_COLUMNS if f"{c}_mean" in summary]
    mat = {}
    for _, r in summary.iterrows():
        if r.candidate == "control":
            continue
        mat[r.candidate] = {c: (r[f"{c}_mean"] - ctrl[f"{c}_mean"]) / max(abs(ctrl[f"{c}_mean"]), 1e-12)
                            for c in cols if np.isfinite(ctrl[f"{c}_mean"]) and ctrl[f"{c}_mean"] != 0}
    return pd.DataFrame(mat).T


@log_exceptions
def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--baseline_run_id", required=True)
    parser.add_argument("--candidates", nargs="*", default=["triggered"],
                        help="'triggered' (default), 'guide', or candidate names")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--budget_fraction", type=float, default=None)
    args = parser.parse_args()
    paths_cfg = config_from_args(args)
    missing = check_registry()
    if missing:
        raise FileNotFoundError(f"Missing mitigation overrides: {missing}")

    bdirs = find_run(paths_cfg, args.baseline_run_id)
    base = load_config(bdirs["logs"] / "config.yaml")
    base.pop("_sources", None)
    pcfg = base["pilot"]
    seeds = args.seeds or pcfg["seeds"]
    budget = args.budget_fraction or pcfg["budget_fraction"]
    primary = pcfg["primary_metric"]
    conditioned = base["training"]["mode"] == "conditioned"
    out = bdirs["outputs"] / "pilot"
    (out / "plots").mkdir(parents=True, exist_ok=True)
    pilot_id, pdirs, logger = init_run(copy.deepcopy(base), "pilot", model="pilot",
                                       parent_run_id=args.baseline_run_id, outputs=False)
    relog = lambda: setup_logger(pilot_id, pdirs["logs"])

    # ---- candidates ----
    if args.candidates == ["triggered"]:
        fm_path = bdirs["failure_analysis"] / "failure_modes.json"
        if not fm_path.exists():
            raise FileNotFoundError(f"{fm_path} missing: run `python -m src.failure_analysis --run_id {args.baseline_run_id}` first")
        modes = load_json(fm_path)["modes"]
        cands = select_candidates(modes, int(pcfg["max_candidates"]), conditioned, exclude_active=base)
        logger.info("Triggered modes: %s", [k for k, v in modes.items() if v["triggered"]])
    elif args.candidates == ["guide"]:
        cands = [CANDIDATES[n] for n in GUIDE_FIXES]
    else:
        cands = [CANDIDATES[n] for n in args.candidates]
    if not cands:
        logger.info("No candidates (no triggered mode has an applicable mitigation): keep the baseline.")
        (out / "decision.md").write_text("# Pilot decision\n\nNo triggered failure mode had a candidate. Keep the baseline.\n")
        return
    logger.info("Candidates: %s | seeds %s | budget %.0f%%", [c.name for c in cands], seeds, 100 * budget)

    # ---- singles ----
    runs = run_variant("control", pilot_config(base, {}, budget, bdirs), seeds, args.baseline_run_id, relog)
    groups: dict[str, list[Candidate]] = {}
    for c in cands:
        groups[c.name] = [c]
        runs += run_variant(c.name, pilot_config(base, combine([c]), budget, bdirs), seeds, args.baseline_run_id, relog)
        pd.DataFrame(runs).to_csv(out / "pilot_runs.csv", index=False)

    summary = summarise(pd.DataFrame(runs), primary)
    scores = score(summary, groups, primary, float(pcfg["max_slice_degradation"]))

    # ---- combinations ----
    if pcfg.get("try_combination") and len(cands) > 1:
        improving = [r.candidate for _, r in scores.iterrows() if r.delta_primary < 0]
        improving = [n for n in scores.sort_values("primary_mean").candidate if n in improving]
        combos = {}
        for kind in pcfg.get("combinations", ["top2"]):
            k = {"top2": 2, "top3": 3, "all": len(improving)}.get(kind)
            if k is None or k < 2 or len(improving) < k or (kind == "all" and k <= 3):
                continue
            members = improving[:k]
            if kind == "top2" and set(groups[members[0]][0].targets) == set(groups[members[1]][0].targets):
                logger.info("Top two target the same mode; skipping top2 combination")
                continue
            combos["+".join(members)] = [groups[m][0] for m in members]
        for name, members in combos.items():
            groups[name] = members
            runs += run_variant(name, pilot_config(base, combine(members), budget, bdirs), seeds, args.baseline_run_id, relog)
            pd.DataFrame(runs).to_csv(out / "pilot_runs.csv", index=False)
        summary = summarise(pd.DataFrame(runs), primary)
        scores = score(summary, groups, primary, float(pcfg["max_slice_degradation"]))

    summary.to_csv(out / "pilot_summary.csv", index=False)
    scores.to_csv(out / "pilot_scores.csv", index=False)
    mat = contribution_matrix(summary)
    mat.to_csv(out / "contribution_matrix.csv")

    # ---- decision ----
    passing = scores[scores.passes]
    ctrl = summary[summary.candidate == "control"].iloc[0]
    if len(passing):
        chosen = passing.iloc[0].candidate
        chosen_override = combine(groups[chosen])
        save_config(chosen_override, out / "chosen_override.yaml")
        verdict = f"**Chosen: `{chosen}`** — validation {primary} {passing.iloc[0].primary_mean:.4f} vs control {ctrl[f'{primary}_mean']:.4f}."
        nxt = (f"python -m src.train --config {base.get('_sources', {}).get('config', 'configs/default.yaml')} "
               f"--override {(out / 'chosen_override.yaml').relative_to(PROJECT_ROOT)} --tag final-{chosen.replace('+', '-')} "
               f"--parent_run_id {args.baseline_run_id}")
    else:
        chosen, verdict, nxt = None, "**No candidate passed all criteria: keep the baseline.**", ""
    lines = ["# Pilot decision", "", f"Baseline: `{args.baseline_run_id}` · budget {budget:.0%} · seeds {seeds} · "
             f"scored on validation only", "", verdict, "",
             "## Criteria", "1. Primary: Δ validation rel. L2 (mean u, v, p), mean over seeds",
             "2. Targeted: Δ in the metric of the mode the candidate addresses",
             "3. Physics: validation PDE residual not worse than control (+1 std)",
             f"4. Guardrail: no Re or AoA slice more than {pcfg['max_slice_degradation']:.0%} worse",
             "5. Significance: improvement larger than the control's seed std", "6. Cost: time per iteration (tie-break)",
             "", f"Control: {primary} = {ctrl[f'{primary}_mean']:.4f} ± {ctrl[f'{primary}_std']:.4f}", "",
             "## Scores", "", scores.to_markdown(index=False, floatfmt=".4g"), "",
             "## Contribution matrix (relative change vs control; negative = better)", "",
             mat.to_markdown(floatfmt="+.1%") if not mat.empty else "n/a"]
    if nxt:
        lines += ["", "## Next step (Stage 7)", "", "```bash", nxt,
                  f"python -m src.failure_analysis --run_id <final_run_id> --compare_to {args.baseline_run_id}", "```"]
    (out / "decision.md").write_text("\n".join(lines) + "\n")

    # ---- plots ----
    slice_cols = [c for c in summary.columns if c.startswith("re_") and c.endswith("_mean")]
    per_slice = summary.set_index("candidate")[slice_cols].rename(columns=lambda c: c[:-5])
    histories = {}
    for _, r in pd.DataFrame(runs).iterrows():
        if r.seed == seeds[0]:
            histories[r.candidate] = pd.read_csv(find_run(paths_cfg, r.run_id)["logs"] / "metrics.csv")
    summary_plot = summary.rename(columns={f"{primary}_mean": f"{primary}_mean"})
    plotting.plot_pilot(summary_plot, per_slice, histories, out / "plots", primary)
    if not mat.empty:
        plotting.plot_contribution_matrix(mat, out / "plots" / "contribution_matrix.png")
    save_json({"chosen": chosen, "groups": {k: [c.name for c in v] for k, v in groups.items()}}, out / "decision.json")
    logger.info("%s", verdict.replace("*", ""))
    logger.info("Pilot outputs in %s", out)


if __name__ == "__main__":
    main()
