"""All graphs. PNG at 300 dpi, labelled axes, Re / AoA / airfoil in titles, figures closed after saving.

Standalone use (re-draw the training plots of a run):
    python -m src.plotting --run_id <run_id>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DPI = 300
COLORS = ["#2a6fdb", "#e07b39", "#3aa676", "#c94f7c", "#7d5fb2", "#8c8c8c", "#d6b33e", "#2bb3c0"]


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _case_title(row) -> str:
    return f"{row['airfoil']}, AoA {row['aoa']:g}°, Re {row['re']:g}"


# ============================================================================ geometry / data
def plot_sensor_layout(cfg: dict, airfoil: str, out: Path, layout: int = 0) -> None:
    """Generator's equal-area regions (layout 0 image) and the chosen layout's 25 sensors."""
    from src.cfd import DOMAIN
    from src.utils import processed_dir

    with np.load(processed_dir(cfg) / "airfoils" / f"{airfoil}.npz") as f:
        img, pos, outline = f["regions_image_L0"], f["sensor_positions"][layout], f["outline"]
    fig, ax = plt.subplots(figsize=(9, 5))
    if img.size > 1:
        ax.imshow(np.ma.masked_less(img, 0) % 10, extent=(DOMAIN["x_min"], DOMAIN["x_max"], DOMAIN["y_min"],
                  DOMAIN["y_max"]), origin="lower", cmap="tab10", vmin=0, vmax=9, alpha=0.35, interpolation="nearest")
    ax.fill(outline[:, 0], outline[:, 1], color="k")
    ax.scatter(pos[:, 0], pos[:, 1], marker="x", color="red", s=40, label=f"sensors (layout {layout})")
    ax.set_aspect("equal")
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title(f"Equal-area regions (layout 0) and sensors, {airfoil}")
    ax.legend(loc="upper right")
    _save(fig, out / f"sensor_layout_{airfoil}_L{layout}.png")


def plot_prepare_summary(cases: pd.DataFrame, cfg: dict, out: Path) -> None:
    if cases.empty:
        return
    fixed = cases[cases.split != "none"]
    if len(fixed):
        counts = fixed.groupby(["re", "split"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4))
        counts.plot.bar(ax=ax, color=COLORS[: counts.shape[1]])
        ax.set_xlabel("Reynolds number")
        ax.set_ylabel("cases")
        ax.set_title("Prepared cases per Re and split")
        _save(fig, out / "cases_per_re.png")
    if (cases.split == "none").any():
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(cases[cases.split == "none"].re, bins=30, color=COLORS[5])
        ax.set_xlabel("Reynolds number")
        ax.set_ylabel("cases")
        ax.set_title("Random-Re batches: Re distribution")
        _save(fig, out / "random_re_hist.png")

    af = cases.drop_duplicates("airfoil")
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, split in enumerate(["train", "val", "test", "none"]):
        g = af[af.split == split]
        if len(g):
            ax.scatter(g.t, g.m, s=14, color=COLORS[i], label=f"{split} ({len(g)})")
    ax.set_xlabel("max thickness t / c")
    ax.set_ylabel("max camber m / c")
    ax.set_title("Prepared airfoils by split")
    ax.legend(fontsize=8)
    _save(fig, out / "airfoils_by_split.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, ((name, re), g) in enumerate(list(cases.groupby(["airfoil", "re"]))[:8]):
        g = g.sort_values("aoa")
        ax.plot(g.aoa, g.cl, "o-", color=COLORS[i % len(COLORS)], label=f"{name}, Re {re:g}")
    ax.set_xlabel("angle of attack (deg)")
    ax.set_ylabel("C_l (CFD)")
    ax.set_title("Lift curves, sample of airfoils (outliers = bad runs)")
    ax.legend(fontsize=7)
    _save(fig, out / "cl_vs_aoa_sample.png")
    for name in af.airfoil.head(3):
        plot_sensor_layout(cfg, name, out, int(cfg["data"].get("layout", 0)))


# ============================================================================ training
def plot_training(metrics_csv: Path, out: Path, title: str = "") -> None:
    if not Path(metrics_csv).exists():
        return
    df = pd.read_csv(metrics_csv)
    if df.empty:
        return
    tr = df[df["L_total"].notna()] if "L_total" in df else df

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, k in enumerate(["L_data", "L_pde", "L_bc", "L_pde_cont", "L_pde_xmom", "L_pde_ymom"]):
        if k in tr and tr[k].notna().any():
            ax.semilogy(tr.iteration, tr[k], label=k, color=COLORS[i], lw=1.4 if k in ("L_data", "L_pde", "L_bc") else 0.8,
                        ls="-" if k in ("L_data", "L_pde", "L_bc") else "--")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_title(f"Loss terms {title}")
    ax.legend(fontsize=8)
    _save(fig, out / "loss_terms.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, k in enumerate(["lambda_data", "lambda_pde", "lambda_bc"]):
        if k in tr:
            ax.plot(tr.iteration, tr[k], label=k, color=COLORS[i])
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("weight")
    ax.set_title(f"Loss weights {title}")
    ax.legend()
    _save(fig, out / "loss_weights.png")

    g = df[df.get("gradnorm_pde", pd.Series(dtype=float)).notna()] if "gradnorm_pde" in df else pd.DataFrame()
    if not g.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for i, k in enumerate(["data", "pde", "bc"]):
            axes[0].semilogy(g.iteration, g[f"gradnorm_{k}"], label=f"||grad L_{k}||", color=COLORS[i])
        axes[0].set_xlabel("iteration")
        axes[0].set_ylabel("gradient norm")
        axes[0].legend()
        for i, k in enumerate(["ratio_bc_pde", "ratio_data_pde"]):
            if k in g:
                axes[1].semilogy(g.iteration, g[k], label=k, color=COLORS[i + 3])
        axes[1].set_xlabel("iteration")
        axes[1].set_ylabel("ratio")
        axes[1].legend()
        fig.suptitle(f"Per-term gradient norms {title}")
        _save(fig, out / "grad_norms.png")

    v = df[df["val_rel_l2_mean"].notna()] if "val_rel_l2_mean" in df else pd.DataFrame()
    if not v.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, k in enumerate(["val_rel_l2_u", "val_rel_l2_v", "val_rel_l2_p", "val_rel_l2_mean"]):
            if k in v:
                ax.semilogy(v.iteration, v[k], label=k.replace("val_", ""), color=COLORS[i], lw=2 if k.endswith("mean") else 1)
        ax.set_xlabel("iteration")
        ax.set_ylabel("relative L2 error")
        ax.set_title(f"Validation error {title}")
        ax.legend()
        _save(fig, out / "val_rel_l2.png")
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, k in enumerate(["val_pde_cont", "val_pde_xmom", "val_pde_ymom", "val_pde_mean"]):
            if k in v:
                ax.semilogy(v.iteration, v[k], label=k.replace("val_", ""), color=COLORS[i])
        ax.set_xlabel("iteration")
        ax.set_ylabel("mean squared residual")
        ax.set_title(f"Validation PDE residual {title}")
        ax.legend()
        _save(fig, out / "val_pde_residual.png")


# ============================================================================ fields
def _tri(xy, outline):
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    cx = xy[tri.triangles].mean(axis=1)
    from src.geometry import inside_airfoil

    tri.set_mask(inside_airfoil(cx, outline))
    return tri


def plot_field_compare(xy, true: dict, preds: dict[str, dict], outline, title: str, path: Path,
                       window=(-1.0, 3.0, -1.5, 1.5)) -> None:
    """Rows u, v, p; columns CFD, each prediction, |error| of the last prediction."""
    sel = (xy[:, 0] > window[0]) & (xy[:, 0] < window[1]) & (xy[:, 1] > window[2]) & (xy[:, 1] < window[3])
    xy = xy[sel]
    tri = _tri(xy, outline)
    names = list(preds)
    ncol = 2 + len(names)
    fig, axes = plt.subplots(3, ncol, figsize=(3.6 * ncol, 8), squeeze=False)
    for i, k in enumerate(["u", "v", "p"]):
        t = true[k][sel]
        lo, hi = np.percentile(t, [1, 99])
        panels = [("CFD", t)] + [(n, preds[n][k][sel]) for n in names]
        if k == "p":
            panels = [(n, val - val.mean()) for n, val in panels]
            t = t - t.mean()
            lo, hi = np.percentile(t, [1, 99])
        for j, (name, val) in enumerate(panels):
            ax = axes[i, j]
            cs = ax.tricontourf(tri, val, levels=np.linspace(lo, hi, 40), cmap="RdBu_r", extend="both")
            fig.colorbar(cs, ax=ax, shrink=0.8)
            ax.set_title(f"{k} {name}", fontsize=9)
        err = np.abs(panels[-1][1] - t)
        ax = axes[i, -1]
        cs = ax.tricontourf(tri, err, levels=40, cmap="magma")
        fig.colorbar(cs, ax=ax, shrink=0.8)
        ax.set_title(f"|{k} error| ({names[-1]})", fontsize=9)
        for ax in axes[i]:
            ax.fill(outline[:, 0], outline[:, 1], color="0.3")
            ax.set_aspect("equal")
            ax.set_xlabel("x / c", fontsize=8)
            ax.set_ylabel("y / c", fontsize=8)
    fig.suptitle(title)
    _save(fig, path)


def plot_scalar_map(xy, values, outline, title: str, path: Path, cmap="magma", log=False,
                    window=(-1.0, 3.0, -1.5, 1.5), sensors=None) -> None:
    sel = (xy[:, 0] > window[0]) & (xy[:, 0] < window[1]) & (xy[:, 1] > window[2]) & (xy[:, 1] < window[3])
    tri = _tri(xy[sel], outline)
    v = values[sel]
    if log:
        v = np.log10(np.abs(v) + 1e-12)
    fig, ax = plt.subplots(figsize=(8, 5))
    cs = ax.tricontourf(tri, v, levels=40, cmap=cmap)
    fig.colorbar(cs, ax=ax, label=("log10 " if log else "") + "value")
    ax.fill(outline[:, 0], outline[:, 1], color="0.3")
    if sensors is not None:
        ax.scatter(sensors[:, 0], sensors[:, 1], marker="x", color="cyan", s=30)
    ax.set_xlim(window[0], window[1])
    ax.set_ylim(window[2], window[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title(title)
    _save(fig, path)


def plot_cp(cp_curves: dict[str, dict], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    first = next(iter(cp_curves.values()))
    ax.plot(first["x"], first["true"], "k.", ms=3, label="CFD")
    for i, (name, c) in enumerate(cp_curves.items()):
        ax.plot(c["x"], c["pred"], ".", ms=3, color=COLORS[i], label=name)
    ax.invert_yaxis()
    ax.set_xlabel("x / c")
    ax.set_ylabel("C_p")
    ax.set_title(title)
    ax.legend()
    _save(fig, path)


# ============================================================================ failure analysis
def plot_failure_analysis(df: pd.DataFrame, out: Path, history: pd.DataFrame | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metric = "rel_l2_mean"
    if df.re.nunique() > 0:
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, split in enumerate(sorted(df.split.unique())):
            g = df[df.split == split].groupby("re")[metric].agg(["mean", "std"]).reset_index()
            ax.errorbar(g.re, g["mean"], yerr=g["std"], fmt="o-", capsize=3, color=COLORS[i], label=split)
        ax.set_xlabel("Reynolds number")
        ax.set_ylabel("relative L2 (mean u, v, p)")
        ax.set_title("Error vs Re (train Re vs held-out Re: generalization gap)")
        ax.legend()
        _save(fig, out / "error_vs_re.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (re, g) in enumerate(df.groupby("re")):
        g = g.groupby("aoa")[metric].mean()
        ax.plot(g.index, g.values, "o-", color=COLORS[i % len(COLORS)], label=f"Re {re:g}")
    ax.set_xlabel("angle of attack (deg)")
    ax.set_ylabel("relative L2 (mean)")
    ax.set_title("Error vs angle of attack")
    ax.legend(fontsize=7)
    _save(fig, out / "error_vs_aoa.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, k, lab in zip(axes, ["t", "m", "airfoil_id"], ["thickness t/c", "camber m/c", "airfoil index"]):
        ax.scatter(df[k], df[metric], s=10, c=df.re, cmap="viridis")
        ax.set_xlabel(lab)
        ax.set_ylabel("relative L2 (mean)")
    fig.suptitle("Error vs geometry (colour = Re)")
    _save(fig, out / "error_vs_geometry.png")

    piv = df.pivot_table(index="re", columns="aoa", values=metric, aggfunc="mean")
    if piv.size:
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(piv.values, aspect="auto", cmap="magma", origin="lower")
        ax.set_xticks(range(piv.shape[1]), [f"{a:g}" for a in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f"{r:g}" for r in piv.index])
        ax.set_xlabel("angle of attack (deg)")
        ax.set_ylabel("Reynolds number")
        fig.colorbar(im, ax=ax, label="relative L2 (mean)")
        ax.set_title("Error heat map, Re x AoA")
        _save(fig, out / "error_heatmap_re_aoa.png")

    if history is not None and "ratio_bc_pde" in history and history.ratio_bc_pde.notna().any():
        h = history[history.ratio_bc_pde.notna()]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.semilogy(h.iteration, h.ratio_bc_pde, label="||grad L_bc|| / ||grad L_pde||", color=COLORS[0])
        ax.semilogy(h.iteration, h.ratio_data_pde, label="||grad L_data|| / ||grad L_pde||", color=COLORS[1])
        ax.set_xlabel("iteration")
        ax.set_ylabel("ratio")
        ax.set_title("Gradient-norm ratios during training")
        ax.legend()
        _save(fig, out / "grad_norm_ratios.png")


def plot_binned(x, y, xlabel: str, ylabel: str, title: str, path: Path, bins: int = 20, logx: bool = False) -> None:
    x, y = np.asarray(x), np.asarray(y)
    edges = np.geomspace(max(x.min(), 1e-4), x.max(), bins + 1) if logx else np.linspace(x.min(), x.max(), bins + 1)
    idx = np.digitize(x, edges) - 1
    cx, my = [], []
    for b in range(bins):
        sel = idx == b
        if sel.sum() > 5:
            cx.append(0.5 * (edges[b] + edges[b + 1]))
            my.append(np.sqrt(np.mean(y[sel] ** 2)))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(cx, my, "o-", color=COLORS[0])
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _save(fig, path)


def plot_worst_cases(entries: list[dict], path: Path) -> None:
    """entries: dicts with xy, true, pred, outline, title (u-velocity only)."""
    if not entries:
        return
    n = len(entries)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3 * n), squeeze=False)
    window = (-1.0, 3.0, -1.5, 1.5)
    for i, e in enumerate(entries):
        xy = e["xy"]
        sel = (xy[:, 0] > window[0]) & (xy[:, 0] < window[1]) & (xy[:, 1] > window[2]) & (xy[:, 1] < window[3])
        tri = _tri(xy[sel], e["outline"])
        t, p = e["true"]["u"][sel], e["pred"]["u"][sel]
        lo, hi = np.percentile(t, [1, 99])
        for j, (name, val, cmap) in enumerate([("CFD u", t, "RdBu_r"), ("PINN u", p, "RdBu_r"),
                                               ("|error|", np.abs(p - t), "magma")]):
            lev = np.linspace(lo, hi, 30) if j < 2 else 30
            cs = axes[i, j].tricontourf(tri, val, levels=lev, cmap=cmap, extend="both" if j < 2 else "neither")
            fig.colorbar(cs, ax=axes[i, j], shrink=0.8)
            axes[i, j].fill(e["outline"][:, 0], e["outline"][:, 1], color="0.3")
            axes[i, j].set_aspect("equal")
            axes[i, j].set_title(f"{name}: {e['title']}", fontsize=8)
            axes[i, j].set_xlabel("x / c", fontsize=8)
            axes[i, j].set_ylabel("y / c", fontsize=8)
    _save(fig, path)


def plot_failure_curve(df: pd.DataFrame, threshold: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, field in zip(axes, ["rel_l2_u", "rel_l2_v", "rel_l2_p"]):
        for i, ((aid, aoa), g) in enumerate(df.groupby(["airfoil", "aoa"])):
            g = g.groupby("re")[field].agg(["mean", "std"]).reset_index()
            ax.errorbar(g.re, g["mean"], yerr=g["std"], fmt="o-", capsize=3, color=COLORS[i % len(COLORS)],
                        label=f"{aid}, {aoa:g}°")
        ax.axhline(threshold, color="k", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("Reynolds number")
        ax.set_title(field)
    axes[0].set_ylabel("relative L2 error")
    axes[0].legend(fontsize=7)
    fig.suptitle("Baseline failure curve (dashed: failure threshold)")
    _save(fig, path)


def plot_ntk(spectra: dict[int, np.ndarray], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (it, ev) in enumerate(sorted(spectra.items())):
        ax.loglog(np.arange(1, len(ev) + 1), np.maximum(ev, 1e-16), color=COLORS[i % len(COLORS)], label=f"iter {it}")
    ax.set_xlabel("index")
    ax.set_ylabel("eigenvalue")
    ax.set_title(title)
    ax.legend()
    _save(fig, path)


def plot_before_after(modes: pd.DataFrame, path: Path) -> None:
    """modes: index = signal, columns = before, after."""
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(modes))
    ax.bar(x - 0.2, modes["before"], 0.4, label="before", color=COLORS[0])
    ax.bar(x + 0.2, modes["after"], 0.4, label="after", color=COLORS[1])
    ax.set_xticks(x, modes.index, rotation=30, ha="right", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("signal value")
    ax.set_title("Failure signals before / after mitigation")
    ax.legend()
    _save(fig, path)


# ============================================================================ pilot
def plot_pilot(summary: pd.DataFrame, per_slice: pd.DataFrame, histories: dict[str, pd.DataFrame],
               out: Path, metric: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    s = summary.sort_values(f"{metric}_mean")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(s.candidate, s[f"{metric}_mean"], xerr=s[f"{metric}_std"], color=[COLORS[0] if c != "control" else COLORS[5] for c in s.candidate])
    ax.set_xlabel(f"{metric} (mean ± std over seeds)")
    ax.set_title("Pilot: primary metric")
    _save(fig, out / "pilot_primary_metric.png")

    if not per_slice.empty:
        re_cols = [c for c in per_slice.columns if c.startswith("re_")]
        if re_cols:
            fig, ax = plt.subplots(figsize=(8, 4))
            for i, (cand, row) in enumerate(per_slice.iterrows()):
                ax.plot([float(c[3:]) for c in re_cols], row[re_cols].values, "o-", color=COLORS[i % len(COLORS)], label=cand)
            ax.set_xlabel("Reynolds number")
            ax.set_ylabel(metric)
            ax.set_title("Pilot: error per Re")
            ax.legend(fontsize=7)
            _save(fig, out / "pilot_per_re.png")

    if histories:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for i, (cand, h) in enumerate(histories.items()):
            for ax, k in zip(axes, ["L_data", "L_pde", "L_bc"]):
                if k in h:
                    hh = h[h[k].notna()]
                    ax.semilogy(hh.iteration, hh[k], color=COLORS[i % len(COLORS)], label=cand, lw=1)
                    ax.set_title(k)
                    ax.set_xlabel("iteration")
        axes[0].legend(fontsize=7)
        fig.suptitle("Pilot loss terms (seed 1)")
        _save(fig, out / "pilot_loss_terms.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(summary.candidate, summary.time_per_iter_ms, color=COLORS[2])
    ax.set_xlabel("time per iteration (ms)")
    ax.set_title("Pilot: cost")
    _save(fig, out / "pilot_cost.png")


def plot_contribution_matrix(mat: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.2 * mat.shape[1] + 3, 0.5 * mat.shape[0] + 2))
    v = mat.values.astype(float)
    lim = np.nanmax(np.abs(v)) if np.isfinite(v).any() else 1
    im = ax.imshow(v, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:+.0%}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="relative change vs control (negative = better)")
    ax.set_title("Contribution matrix: fix x failure signal")
    _save(fig, path)


# ============================================================================ evaluation
def plot_by_re(dfs: dict[str, pd.DataFrame], metric: str, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, df) in enumerate(dfs.items()):
        g = df.groupby("re")[metric].agg(["mean", "std"]).reset_index()
        ax.errorbar(g.re, g["mean"], yerr=g["std"], fmt="o-", capsize=3, color=COLORS[i % len(COLORS)], label=name)
    ax.set_xlabel("Reynolds number")
    ax.set_ylabel(metric)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_parity(dfs: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, k in zip(axes, ["cl", "cd"]):
        for i, (name, df) in enumerate(dfs.items()):
            if df[f"{k}_true"].notna().any():
                ax.scatter(df[f"{k}_true"], df[f"{k}_pred"], s=10, color=COLORS[i % len(COLORS)], label=name)
        lims = ax.get_xlim()
        ax.plot(lims, lims, "k--", lw=0.8)
        ax.set_xlabel(f"{k.upper()} CFD")
        ax.set_ylabel(f"{k.upper()} PINN")
        ax.set_title(f"{k.upper()} parity")
        ax.legend(fontsize=8)
    _save(fig, path)


def plot_error_by_shape(df: pd.DataFrame, metric: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, k, lab in zip(axes, ["t", "m", "aoa"], ["thickness t/c", "camber m/c", "angle of attack (deg)"]):
        bins = pd.qcut(df[k], 4, duplicates="drop") if k != "aoa" else df[k]
        g = df.groupby(bins, observed=True)[metric].mean()
        ax.bar(range(len(g)), g.values, color=COLORS[0])
        ax.set_xticks(range(len(g)), [str(i) for i in g.index], rotation=30, ha="right", fontsize=7)
        ax.set_xlabel(lab)
        ax.set_ylabel(metric)
    fig.suptitle("Test-airfoil error by shape feature and angle")
    _save(fig, path)


# ============================================================================ standalone
def main() -> None:
    from src.config import load_config
    from src.utils import find_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dirs = find_run(cfg, args.run_id)
    plot_training(dirs["logs"] / "metrics.csv", dirs["plots"], args.run_id)
    import logging

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("capstone").info("Plots written to %s", dirs["plots"])


if __name__ == "__main__":
    main()
