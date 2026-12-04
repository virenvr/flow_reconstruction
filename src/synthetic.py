"""Fake generator output for smoke-testing the PINN pipeline without OpenFOAM.

Writes exactly what ``src/datagen/generate_dataset.py`` writes (airfoils.json, mesh/, fields/, cases/,
sensors/, index.csv) for a handful of batch-0 airfoils, using the generator's own functions for the
airfoil pool (save_list), sensor layouts and readings (make_layout, save_sensors) and the index
(write_index). Only the cell centres and the flow are made up: a boundary-layer-like field that is
NOT a Navier-Stokes solution. Use it with ``configs/smoke.yaml`` (data under data/smoke/), never with
real data.

    python -m src.synthetic --config configs/smoke.yaml
"""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from src.cfd import AF, C, GD, SN, cfd_dir, run_name
from src.config import add_config_args, config_from_args
from src.logger import log_exceptions
from src.utils import init_run, seed_everything


def fake_fields(xy: np.ndarray, d: np.ndarray, aoa: float, re: float) -> tuple[np.ndarray, ...]:
    a = np.deg2rad(aoa)
    delta = 2.0 / np.sqrt(re)
    f = 1.0 - np.exp(-np.maximum(d, 0) / delta)
    bump = 0.3 * np.exp(-((xy[:, 0] - 0.3) ** 2 + xy[:, 1] ** 2) / 0.5)
    u = np.cos(a) * f * (1 + bump)
    v = np.sin(a) * f + 0.1 * np.sin(a) * bump
    p = 0.5 * (1.0 - u**2 - v**2) * np.exp(-np.maximum(xy[:, 0] - 3, 0) / 3)
    return u, v, p


def cell_cloud(P: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Cell-centre-like cloud, refined near the airfoil."""
    (x0, x1), (y0, y1) = C.DOMAIN
    pts = []
    while sum(len(q) for q in pts) < n:
        uni = np.stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)], axis=1)
        near = np.stack([rng.normal(0.5, 0.8, n), rng.normal(0, 0.5, n)], axis=1)
        cand = np.concatenate([uni[: n // 2], near[: n // 2]])
        ok = (cand[:, 0] > x0) & (cand[:, 0] < x1) & (cand[:, 1] > y0) & (cand[:, 1] < y1)
        cand = cand[ok]
        cand = cand[~AF.inside(cand, P)]
        cand = cand[AF.distance(cand, P) > 2e-3]
        pts.append(cand)
    return np.concatenate(pts)[:n]


@log_exceptions
def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--n_cells", type=int, default=3000)
    parser.add_argument("--airfoils_per_split", type=int, default=2)
    parser.add_argument("--alphas", type=float, nargs="*", default=[-4, 4, 12])
    parser.add_argument("--layouts", type=int, default=2)
    parser.add_argument("--sensor_samples", type=int, default=20000)
    parser.add_argument("--random_re_airfoils", type=int, default=1,
                        help="also make this many batch-1 airfoils in random-Re mode (split 'none')")
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg["seed"])
    _, _, logger = init_run(cfg, "synthetic", model="data")
    root = cfd_dir(cfg)
    if (root / "index.csv").exists():
        raise FileExistsError(f"{root / 'index.csv'} exists; delete {root} to regenerate the synthetic data")
    root.mkdir(parents=True, exist_ok=True)

    pool = AF.all_airfoils()
    afs = [a for s in ("train", "val", "test") for a in [x for x in pool if x.batch == 0 and x.split == s][: args.airfoils_per_split]]
    if args.random_re_airfoils:
        for a in [x for x in pool if x.batch == 1]:
            a.set_random_re()                       # the whole batch is in random-Re mode, as in the generator
        afs += [x for x in pool if x.batch == 1][: args.random_re_airfoils]
        (root / "batch_modes.json").write_text(json.dumps({"0": {"re_mode": "split"},
                                                           "1": {"re_mode": "random", "n_re": C.N_RANDOM_RE}}))
    AF.save_list(pool, root)
    alphas = tuple(int(a) for a in args.alphas)
    rng = np.random.default_rng(cfg["seed"])

    for af in afs:
        P = af.outline()
        xy = cell_cloud(P, args.n_cells, rng)
        sdf = AF.signed_distance(xy, P)
        surf, surf_n = AF.sample_outline(P, C.SURFACE_POINTS, rng)
        wall, wall_n = AF.sample_outline(P, 300, rng)
        (root / "mesh").mkdir(exist_ok=True)
        np.savez_compressed(root / "mesh" / f"{af.name}.npz", xy=xy.astype(np.float32), sdf=sdf.astype(np.float32),
                            outline=P, surface_xy=surf.astype(np.float32), surface_normal=surf_n.astype(np.float32),
                            wall_xy=wall.astype(np.float32), wall_normal=wall_n.astype(np.float32),
                            wall_cells=np.zeros(len(wall), np.int64))
        fdir = root / "fields" / af.name
        fdir.mkdir(parents=True, exist_ok=True)
        book = {"airfoil": af.name, "split": af.split, "naca": af.code, "n_cells": len(xy), "runs": {}}
        keys, fields = [], []
        for Re in af.reynolds():
            for al in alphas:
                u, v, p = fake_fields(xy, sdf, al, Re)
                _, _, pw = fake_fields(wall, np.zeros(len(wall)), al, Re)
                cl, cd = 0.1 * al, 0.02 + 1.0 / np.sqrt(Re)
                name = run_name(al, Re)
                np.savez_compressed(fdir / f"{name}.npz", u=u.astype(np.float32), v=v.astype(np.float32),
                                    p=p.astype(np.float32), cp=(2 * pw).astype(np.float32), alpha=al, Re=Re,
                                    cl=cl, cd=cd, status="converged")
                book["runs"][name] = {"alpha": al, "Re": Re, "status": "converged", "cl": cl, "cd": cd,
                                      "iterations": 100, "seconds": 60.0}
                keys.append((al, Re))
                fields.append((u, v))
        (root / "cases").mkdir(exist_ok=True)
        (root / "cases" / f"{af.name}.json").write_text(json.dumps(book, indent=1, default=float))
        L = SN.Lattice(P, args.sensor_samples)
        layouts = [SN.make_layout(af.name, P, k, L) for k in range(args.layouts)]
        SN.save_sensors(root / "sensors" / f"{af.name}.npz", af.name, layouts, keys, xy, fields, list(C.NOISE_LEVELS))
        logger.info("%s (%s): %d runs, %d layouts", af.name, af.split, len(keys), len(layouts))

    ns = SimpleNamespace(data_dir=str(root), quick=False, alphas=alphas)
    man = GD.write_index(afs, ns)
    logger.info("Synthetic generator output in %s: %d / %d runs usable", root, man["usable"], man["planned"])


if __name__ == "__main__":
    main()
