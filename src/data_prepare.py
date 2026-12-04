"""Stage 2 data preparation: the generator's output -> per-case files grouped by Reynolds number.

    python -m src.data_prepare --config configs/default.yaml [--batch 0 1]

Reads the dataset written by ``src/datagen/generate_dataset.py`` (``data.cfd_dir``):
    airfoils.json                  pool: name, index, batch, split, re_mode, m, p, t, shape_code
    index.csv                      one row per planned run (status, C_l, C_d, seconds, field file)
    mesh/<afl>.npz                 cell centres xy, signed distance sdf, outline, wall_xy / wall_normal
    fields/<afl>/<run>.npz         u, v, p on the cells, cp on the wall faces, cl, cd
    sensors/<afl>.npz              25-sensor layouts and readings, read with datagen's load_sensors()

Writes (``data.processed_dir``):
    airfoils/<afl>.npz             mesh (xy, sdf, outline, wall faces), shape code, sensor positions, regions
    Re_<re>/case_<afl>_a<+aa>.npz  u, v, p, wall cp, sensors (every layout x noise level), metadata
    cases.csv, splits.json, stats.json (training sensors only), prepare_summary.json

Only usable runs are kept (status converged / settled / transient_mean, files present, finite values,
sensors stored); everything else is listed in prepare_summary.json with the reason. No new data are
made here: sensor placement and noise come from the generator unchanged.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import plotting
from src.cfd import (N_SENSORS, NOISE_LEVELS, OK_STATUS, SN, cfd_dir, field_path, mesh_path, pool_table,
                     re_by_split, read_index, sensors_path)
from src.config import add_config_args, config_from_args
from src.logger import log_exceptions
from src.utils import case_filename, init_run, processed_dir, re_folder, save_json, seed_everything


def n_layouts_in(npz) -> int:
    return sum(1 for k in npz.files if k.startswith("pos_L"))


def split_ok(row: pd.Series) -> bool:
    """train / val / test runs must use their split's Re; random-Re runs (split 'none') any Re."""
    if row.split == "none":
        return True
    return float(row.Re) in re_by_split(row.split)


@log_exceptions
def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--batch", type=int, nargs="*", default=None, help="Only these generator batches")
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg["seed"])
    _, dirs, logger = init_run(cfg, "data-prepare", model="data")
    t0 = time.time()
    dcfg = cfg["data"]
    pdir = processed_dir(cfg)
    (pdir / "airfoils").mkdir(parents=True, exist_ok=True)
    logger.info("Generator output: %s", cfd_dir(cfg))

    pool = pool_table(cfg).set_index("airfoil")
    index = read_index(cfg)
    batches = args.batch if args.batch is not None else dcfg.get("batches")
    if batches is not None:
        index = index[index.batch.isin(batches)]
    logger.info("index.csv: %d planned runs, %d airfoils, batches %s", len(index), index.airfoil.nunique(),
                sorted(index.batch.unique().tolist()))

    dropped: list[dict] = []

    def drop(r, reason):
        dropped.append({"airfoil": r.airfoil, "alpha": float(r.alpha), "Re": float(r.Re), "split": r.split,
                        "status": r.status, "reason": reason})

    usable = index.status.isin(OK_STATUS)
    for _, r in index[~usable].iterrows():
        drop(r, f"status {r.status}" + (f": {r.error}" if isinstance(r.get("error"), str) else ""))
    index = index[usable]
    bad = ~index.apply(split_ok, axis=1)
    for _, r in index[bad].iterrows():
        drop(r, f"Re {r.Re} not in the {r.split} Re set")
    index = index[~bad]

    noise_levels = list(NOISE_LEVELS)
    records = []
    for name, grp in index.groupby("airfoil"):
        info = pool.loc[name]
        mp, sp = mesh_path(cfg, name), sensors_path(cfg, name)
        if not mp.exists() or not sp.exists():
            missing = "mesh" if not mp.exists() else "sensors"
            for _, r in grp.iterrows():
                drop(r, f"no {missing} file (run the generator's {'simulate' if missing == 'mesh' else 'sensors'} step)")
            logger.warning("%s: no %s file, %d runs skipped", name, missing, len(grp))
            continue
        mesh = np.load(mp)
        with np.load(sp) as s:
            n_lay = n_layouts_in(s)
            positions = np.stack([s[f"pos_L{k}"] for k in range(n_lay)]).astype(np.float32)   # (L, 25, 2)
            regions = s["regions_image_L0"] if "regions_image_L0" in s.files else np.zeros((1, 1), np.int8)
        np.savez_compressed(
            pdir / "airfoils" / f"{name}.npz",
            xy=mesh["xy"].astype(np.float32), sdf=mesh["sdf"].astype(np.float32),
            outline=mesh["outline"].astype(np.float32), wall_xy=mesh["wall_xy"].astype(np.float32),
            wall_normal=mesh["wall_normal"].astype(np.float32),
            shape_code=np.array([info.m_code, info.p_code, info.t_code], np.float32),
            m=info.m, p=info.p, t=info.t, split=info.split, batch=int(info.batch), airfoil_id=int(info.airfoil_id),
            sensor_positions=positions, regions_image_L0=regions)
        n_cells = len(mesh["xy"])

        kept = 0
        for _, r in grp.iterrows():
            fp = field_path(cfg, name, r.alpha, r.Re)
            if not fp.exists():
                drop(r, "field file missing")
                continue
            with np.load(fp) as f:
                u, v, p, cp = f["u"], f["v"], f["p"], f["cp"]
                cl, cd = float(f["cl"]), float(f["cd"])
            if len(u) != n_cells or not all(np.isfinite(x).all() for x in (u, v, p)):
                drop(r, "field size mismatch or non-finite values")
                continue
            try:
                clean = np.stack([np.stack(_read(sp, r, k, 0.0), -1) for k in range(n_lay)])          # (L, 25, 2)
                noisy = np.stack([np.stack([np.stack(_read(sp, r, k, lvl), -1) for lvl in noise_levels])
                                  for k in range(n_lay)])                                         # (L, K, 25, 2)
            except ValueError as exc:                     # run not in the sensor file (stale sensors)
                drop(r, f"sensors: {exc}")
                continue
            out_dir = re_folder(cfg, r.Re)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / case_filename(name, r.alpha)
            np.savez_compressed(
                out, u=u.astype(np.float32), v=v.astype(np.float32), p=p.astype(np.float32),
                cp=np.asarray(cp, np.float32), sensor_uv_clean=clean.astype(np.float32),
                sensor_uv=noisy.astype(np.float32), noise_levels=np.array(noise_levels, np.float32),
                airfoil=name, alpha=float(r.alpha), Re=float(r.Re), split=r.split, cl=cl, cd=cd,
                status=r.status)
            records.append({"airfoil": name, "airfoil_id": int(info.airfoil_id), "batch": int(info.batch),
                            "aoa": float(r.alpha), "re": float(r.Re), "split": r.split, "re_mode": info.re_mode,
                            "path": str(out.relative_to(pdir)), "m": info.m, "p": info.p, "t": info.t,
                            "n_cells": n_cells, "cl": cl, "cd": cd, "solve_time_s": float(r.seconds)
                            if pd.notna(r.get("seconds")) else np.nan, "cfd_status": r.status})
            kept += 1
        logger.info("%s (%s, batch %d): %d / %d runs kept, %d sensor layouts", name, info.split,
                    int(info.batch), kept, len(grp), n_lay)

    cases = pd.DataFrame(records)
    if cases.empty:
        raise RuntimeError("No usable runs found: check data.cfd_dir and the generator's index.csv")
    cases.to_csv(pdir / "cases.csv", index=False)

    splits = {s: {"airfoils": sorted(cases[cases.split == s].airfoil.unique().tolist()),
                  "re": sorted(float(x) for x in cases[cases.split == s].re.unique()),
                  "n_cases": int((cases.split == s).sum())}
              for s in ("train", "val", "test", "none")}
    splits["heldout_aoa"] = dcfg["heldout_aoa"]
    splits["batches"] = sorted(int(b) for b in cases.batch.unique())
    save_json(splits, pdir / "splits.json")

    stats = {}
    tr = cases[cases.split == "train"]
    if len(tr):
        sens = []
        for pth in tr.path:
            with np.load(pdir / pth) as f:
                sens.append(f["sensor_uv_clean"][0])
        s = np.concatenate(sens)
        stats = {"u_mean": float(s[:, 0].mean()), "u_std": float(s[:, 0].std()),
                 "v_mean": float(s[:, 1].mean()), "v_std": float(s[:, 1].std()),
                 "source": "training split, layout 0, clean sensor readings"}
    save_json(stats, pdir / "stats.json")

    per = cases.groupby(["split", "re"]).size().unstack(fill_value=0)
    summary = {
        "cfd_dir": str(cfd_dir(cfg)),
        "cases_per_split_re": {s: {str(k): int(v) for k, v in row.items() if v} for s, row in per.iterrows()},
        "aoa_coverage": {s: sorted(cases[cases.split == s].aoa.unique().tolist()) for s in cases.split.unique()},
        "sensor_count": N_SENSORS, "noise_levels": noise_levels, "dropped": dropped,
        "elapsed_s": round(time.time() - t0, 1)}
    save_json(summary, pdir / "prepare_summary.json")
    pd.DataFrame(dropped).to_csv(dirs["results"] / "dropped_runs.csv", index=False)
    logger.info("Cases per split and Re:\n%s", per.to_string())
    logger.info("Kept %d runs, dropped %d (reasons in prepare_summary.json)", len(cases), len(dropped))
    plotting.plot_prepare_summary(cases, cfg, dirs["plots"])
    logger.info("Data preparation done in %.1fs -> %s", time.time() - t0, pdir)


def _read(path, row, layout: int, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Sensor (u, v) for one run through the generator's own reader."""
    s = SN.load_sensors(path, row.alpha, row.Re, layout=layout, noise=noise)
    return s["u"], s["v"]


if __name__ == "__main__":
    main()
