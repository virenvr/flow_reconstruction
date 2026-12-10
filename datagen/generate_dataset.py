#!/usr/bin/env python3
"""
generate_dataset.py - OpenFOAM ground truth and sensor data for the 400-airfoil study, simulated in
batches of 100 (batch 0 = afl_000-099, batch 1 = afl_100-199, batch 2, batch 3).

Run batch 0 first; add batch 1, 2, 3 only if more data is needed (--batch 1, ...). Each batch is a
Latin hypercube on its own and fills in the gaps between the batches already run (see airfoils.py).

Cases per batch (4,860 steady runs; 19,440 for all 4 batches):
    train  60 airfoils x 9 angles (-4 ... 12 deg, step 2) x Re 100, 200, 400, 600, 800
    val    20 airfoils x 9 angles x Re 150, 350, 500, 700, 900, 1000
    test   20 airfoils x 9 angles x Re 150, 350, 500, 700, 900, 1000

Per airfoil (one worker): mesh once, then every Re (ascending) and every angle (ascending) in
sequence, each run starting from the converged fields of the same angle at the previous Re (or the
previous angle at this Re), steady SIMPLE until the U and p residuals are below 1e-6. A run is
    converged       residual criterion met
    settled         residuals stalled, but C_l and C_d stopped changing (range < FORCE_TOL over the last
                    FORCE_WINDOW of the iterations): steady, kept
    transient_mean  C_l / C_d kept oscillating (vortex shedding): rerun with pimpleFoam from the last
                    iterate and time-averaged over t = T_AVERAGE_FROM ... T_TRANSIENT
    dropped         oscillating, and the transient fallback is off (--no-transient) or failed
    failed          the solver crashed (error recorded)

Batches (--batch): simulate / sensors / all / meshstudy default to batch 0; list shows all batches;
index and check default to every batch that has results on disk.

Random-Re mode (--random-re, batches 1-3 only): no 60/20/20 split (split "none"); every airfoil runs at
N_RANDOM_RE (--n-re) random Reynolds numbers in [100, 1000], one per equal-width band, all 9 angles
(4,500 runs per batch at 5 Re). The choice is saved per batch in batch_modes.json the first time the
batch is simulated, so reruns, sensors, index and check use the same Re; switching a batch that already
has results needs --overwrite. Batch 0 always keeps the fixed-Re split design.

Steps
    list        the airfoils, batches, splits and run counts
    meshstudy   mesh convergence: MESH_STUDY_AIRFOILS airfoils of the batch at 12 deg, Re 1000, 3 mesh levels
    simulate    the CFD runs                                   -> mesh/, fields/, cases/, logs/
    sensors     25-sensor layouts (5 seeds) and noisy readings  -> sensors/
    all         simulate + sensors, airfoil by airfoil (default)
    index       index.csv (one row per run), manifest.json, and the status table below
    check       every planned run accounted for, files readable; plots C_l vs angle -> cl_alpha.png
    status      one outcome per airfoil -> status.csv, status_summary.txt (also printed):
                    converged        every planned run usable (converged / settled / transient_mean)
                    not_converged    no failures, but runs that never converged (dropped)
                    pipeline_failed  the airfoil's last job failed (mesh, sensors, ...) or a run crashed
                    incomplete       started, but runs missing (e.g. time limit)
                    not_started
    retrylist   the started airfoils that need another attempt (one per line; used by retry_unconverged.sbatch)

Retries: --retry failed dropped [settled] redoes only runs with those statuses (missing runs always run;
usable runs are kept and seed the continuation); --iter-scale 3 raises the SIMPLE iteration limit.
Each run record keeps its attempt number and previous status.

Output (--data-dir, default data/)
    airfoils.json, airfoils.csv, airfoils.png   all 400: shapes, shape codes, batches, splits
    mesh/<afl>.npz            xy (N, 2) cell centres, sdf (N,), outline, surface_xy/normal (SURFACE_POINTS),
                              wall_xy/normal (wall faces), bnd_farfield_xy, bnd_outlet_xy
    fields/<afl>/<run>.npz    u v p (N,) on the cell centres, cp (wall faces), alpha, Re, cl, cd, status
                              run = a+08_Re0400 etc.
    cases/<afl>.json          every run's record: status, iterations, residuals, C_l, C_d, timing
    sensors/<afl>.npz         layouts 0-4 and readings; read with sensors.load_sensors
    logs/<afl>/<run>.log.gz   solver logs; logs/<afl>/mesh/ blockMesh, snappyHexMesh, checkMesh
    logs/<afl>/events.log     timeline of the airfoil: every start, mesh, run result and pipeline failure,
                              with time, host and Slurm job
    status/<afl>.json         the airfoil's last pipeline attempt (result, failed stage, error) + history
    status.csv, status_summary.txt   outcome of every airfoil (see the status step)
    batch_modes.json          Re mode of each batch that was simulated
    mesh_study.json, index.csv (one row per run, with batch), manifest.json (by batch and split), cl_alpha.png

Usage
    python generate_dataset.py list                                  # all 400 airfoils
    python generate_dataset.py list --batch 0
    python generate_dataset.py all --only afl_000 --quick            # pipeline test, minutes
    python generate_dataset.py meshstudy --jobs 30                   # on batch 0
    python generate_dataset.py all --batch 0 --jobs 36 --shard 0/3   # 1/3 of batch 0 (Slurm task 0)
    python generate_dataset.py all --batch 1 --jobs 36 --shard 0/3   # 100 more airfoils, later, if needed
    python generate_dataset.py all --batch 2 --random-re --jobs 36   # 100 more at random Re, no split
    python generate_dataset.py list --batch 2 --random-re            # preview the random Re values
    python generate_dataset.py index ; python generate_dataset.py check ; python generate_dataset.py status
    python generate_dataset.py all --only afl_007 --retry failed dropped --iter-scale 3   # retry one airfoil
OpenFOAM is found on PATH, or through --foam-prefix (e.g. "apptainer exec openfoam.sif bash foamexec.sh").
Re-running continues: finished runs are skipped (--overwrite redoes them).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from airfoils import (Airfoil, all_airfoils, batch_airfoils, preview, sample_outline, save_list,  # noqa: E402
                      signed_distance)
from openfoam import (Foam, build_mesh, gzip_logs, run_streaming, solver_log_summary, wall_forces,  # noqa: E402
                      wall_geometry, write_run)
from sensors import Lattice, make_layout, name_seed, save_sensors  # noqa: E402

OK = ("converged", "settled", "transient_mean")


def run_name(alpha, Re):
    return f"a{int(alpha):+03d}_Re{int(Re):04d}"


def plan(af: Airfoil, a):
    """(Re, alpha) in run order: Re ascending, angle ascending."""
    res = af.reynolds()
    if a.quick:
        res = res[:C.QUICK["n_re"]]
    return [(Re, al) for Re in res for al in a.alphas]


# ======================================================================================
# One run
# ======================================================================================


def settled(hist, window=C.FORCE_WINDOW, tol=C.FORCE_TOL):
    """C_l and C_d ranges over the last `window` of the history (at least 5 samples) below tol."""
    if len(hist) < 5:
        return False, None
    H = np.array(hist)
    tail = H[H[:, 0] >= H[-1, 0] * (1 - window)]
    tail = tail if len(tail) >= 5 else H[-5:]
    rng = float(max(np.ptp(tail[:, 1]), np.ptp(tail[:, 2])))
    return rng < tol, rng


def run_case(foam, d, cc, wall, alpha, Re, init, a):
    """One steady run (plus the transient fallback). Returns (record, (U, p) or None)."""
    t0, nu = time.time(), 1.0 / Re
    rec = {"alpha": alpha, "Re": Re, "nu": nu}
    hist, last = [], {}

    def on_step(t, U, p):
        cl, cd, _ = wall_forces(U, p, wall, nu, alpha)
        hist.append((t, cl, cd))
        last["f"] = (np.array(U), np.array(p))

    write_run(d, alpha, nu, init, steady=True, end=a.max_iter, write=a.write_every)
    run_streaming(foam, foam.steady, d, len(cc), on_step)
    conv, iters, res = solver_log_summary(d)
    if "f" not in last:
        raise RuntimeError("the solver wrote no fields")
    flat, frange = settled(hist)
    U, p = last["f"]
    cl, cd, cp = wall_forces(U, p, wall, nu, alpha)
    rec.update(iterations=int(hist[-1][0]), residual_converged=conv, final_residuals=res,
               force_range=frange, cl=cl, cd=cd, init="previous run" if init is not None else "uniform")
    rec["status"] = "converged" if conv else ("settled" if flat else "unsteady")
    rec["seconds_steady"] = round(time.time() - t0, 1)
    logs = [("steady", Path(d) / "log.solver")]
    if rec["status"] == "unsteady":
        gzip_logs(d)
        shutil.move(str(Path(d) / "log.solver.gz"), Path(d) / "log.steady.gz")
        logs = [("steady", Path(d) / "log.steady.gz")]
        if a.transient:
            try:
                U, p, tr = transient(foam, d, cc, wall, alpha, nu, (U, p), a)
                cl, cd, cp = wall_forces(U, p, wall, nu, alpha)
                rec.update(status="transient_mean", cl=cl, cd=cd, transient=tr)
                logs.append(("transient", Path(d) / "log.solver"))
            except Exception as e:  # noqa: BLE001
                rec.update(status="dropped", transient_error=f"{type(e).__name__}: {e}")
                logs.append(("transient", Path(d) / "log.solver"))
        else:
            rec["status"] = "dropped"
    rec["seconds"] = round(time.time() - t0, 1)
    rec["cp"] = cp
    return rec, (U, p), logs


def transient(foam, d, cc, wall, alpha, nu, init, a):
    """pimpleFoam from `init` to T_TRANSIENT; mean fields over t >= T_AVERAGE_FROM."""
    acc = {"n": 0, "U": np.zeros((len(cc), 2)), "p": np.zeros(len(cc))}
    hist = []

    def on_step(t, U, p):
        cl, cd, _ = wall_forces(U, p, wall, nu, alpha)
        hist.append((t, cl, cd))
        if t >= a.t_average_from - 1e-9:
            acc["n"] += 1
            acc["U"] += U
            acc["p"] += p

    write_run(d, alpha, nu, init, steady=False, end=a.t_transient, write=C.TRANSIENT_WRITE_DT)
    run_streaming(foam, foam.transient, d, len(cc), on_step)
    if acc["n"] < 2:
        raise RuntimeError("transient run ended before the averaging window")
    H = np.array(hist)
    tail = H[H[:, 0] >= a.t_average_from - 1e-9]
    info = {"t_end": float(H[-1, 0]), "t_average_from": a.t_average_from, "n_averaged": acc["n"],
            "cl_mean": float(tail[:, 1].mean()), "cl_amplitude": float(0.5 * np.ptp(tail[:, 1])),
            "cd_mean": float(tail[:, 2].mean()), "cd_amplitude": float(0.5 * np.ptp(tail[:, 2]))}
    return acc["U"] / acc["n"], acc["p"] / acc["n"], info


# ======================================================================================
# Tracking: per-airfoil event logs and status records
# ======================================================================================

HOST = os.uname().nodename
JOB = (f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}"
       if os.environ.get("SLURM_ARRAY_JOB_ID") else os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}"))


class StageError(RuntimeError):
    """An airfoil-level failure, tagged with the pipeline stage it happened in."""

    def __init__(self, stage, err):
        super().__init__(f"{stage}: {type(err).__name__}: {err}")
        self.stage = stage


def log_event(root, af, msg):
    """One line in logs/<afl>/events.log (one writer per airfoil at a time, so no locking needed)."""
    d = Path(root) / "logs" / af.name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "events.log", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {HOST}  job {JOB}  {msg}\n")


def write_status(root, af, rec, a, stage, seconds):
    """status/<afl>.json: the airfoil's latest pipeline attempt plus the history of all attempts."""
    f = Path(root) / "status" / f"{af.name}.json"
    prev = json.loads(f.read_text()) if f.exists() else {}
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": HOST, "job": JOB, "step": a.step,
             "result": rec["status"], "stage": stage, "error": rec.get("error"), "runs": rec.get("runs"),
             "sensor_runs": rec.get("sensor_runs"), "iter_scale": a.iter_scale, "retry": a.retry,
             "seconds": round(seconds, 1)}
    out = {"airfoil": af.name, "batch": af.batch, "split": af.split, "re_mode": af.re_mode,
           "reynolds": list(af.reynolds()), "last": entry, "history": (prev.get("history", []) + [entry])[-100:]}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(out, indent=1, default=str))
    os.replace(tmp, f)


# ======================================================================================
# One airfoil
# ======================================================================================


def save_mesh(af, cc, patches, a, out):
    P = af.outline()
    wall = wall_geometry(cc, patches["obstacle"])
    surf, surf_n = sample_outline(P, a.surface_points, np.random.default_rng(name_seed(af.name)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, xy=cc.astype(np.float32), sdf=signed_distance(cc, P).astype(np.float32),
                        outline=P, surface_xy=surf.astype(np.float32), surface_normal=surf_n.astype(np.float32),
                        wall_xy=wall["xy"].astype(np.float32), wall_normal=wall["normal"].astype(np.float32),
                        wall_cells=wall["cells"],
                        **{f"bnd_{k}_xy": v["centres"].astype(np.float32) for k, v in patches.items()
                           if v["centres"] is not None and k != "obstacle"})
    return wall


def simulate(af: Airfoil, a):
    root = Path(a.data_dir)
    fdir, cj = root / "fields" / af.name, root / "cases" / f"{af.name}.json"
    runs = plan(af, a)
    book = json.loads(cj.read_text()) if cj.exists() and not a.overwrite else {}
    book.setdefault("runs", {})

    def done(name):
        """Finished and not to be redone: usable (fields on disk) or dropped, and not in --retry."""
        r = book["runs"].get(name, {})
        if r.get("status") in a.retry:
            return False
        return r.get("status") in OK and (fdir / f"{name}.npz").exists() or r.get("status") == "dropped"
    todo = [run_name(al, Re) for Re, al in runs if not done(run_name(al, Re))]
    if not todo:
        return summarize(af, book)
    log_event(root, af, f"start {len(todo)} of {len(runs)} runs (retry {a.retry or '-'}, iter x{a.iter_scale:g})")

    foam, P, t0 = Foam(a.foam_prefix), af.outline(), time.time()
    d = Path(a.work_dir) / af.name
    try:
        cc, patches, mesh_ok = build_mesh(d, P, a.fine, a.far, foam)
        mesh_file = root / "mesh" / f"{af.name}.npz"
        if mesh_file.exists() and not a.overwrite and len(np.load(mesh_file)["xy"]) != len(cc):
            raise RuntimeError("the rebuilt mesh differs from mesh/<afl>.npz: delete it or use --overwrite")
        wall = save_mesh(af, cc, patches, a, mesh_file)
    except Exception as e:  # noqa: BLE001
        log_dir = root / "logs" / af.name / "mesh"
        log_dir.mkdir(parents=True, exist_ok=True)
        if d.exists():
            gzip_logs(d)
            for f in d.glob("log.*.gz"):
                shutil.copy(f, log_dir / f.name)
        raise StageError("mesh", e) from e
    log_event(root, af, f"mesh ok: {len(cc)} cells, checkMesh {'OK' if mesh_ok else 'FAILED'}")
    log_dir = root / "logs" / af.name
    (log_dir / "mesh").mkdir(parents=True, exist_ok=True)
    gzip_logs(d)
    for f in d.glob("log.*.gz"):
        shutil.copy(f, log_dir / "mesh" / f.name)
    book.update(airfoil=af.name, split=af.split, naca=af.code, geometry=af.to_dict(), n_cells=int(len(cc)),
                checkmesh_ok=mesh_ok, mesh={"fine": a.fine, "far": a.far}, openfoam=foam.version,
                quick=bool(a.quick), domain={"x": list(C.DOMAIN[0]), "y": list(C.DOMAIN[1])},
                seconds_mesh=round(time.time() - t0, 1))
    fdir.mkdir(parents=True, exist_ok=True)

    by_alpha, prev = {}, None                         # continuation: same angle at the previous Re
    for Re, al in runs:
        name = run_name(al, Re)
        if done(name) and book["runs"][name].get("status") in OK and not a.overwrite:
            f = np.load(fdir / f"{name}.npz")
            prev = by_alpha[al] = (np.c_[f["u"], f["v"]].astype(float), f["p"].astype(float))
            continue
        if done(name) and not a.overwrite:            # dropped earlier: keep that decision
            continue
        init = by_alpha.get(al, prev)
        old = book["runs"].get(name)
        try:
            rec, fields, logs = run_case(foam, d, cc, wall, al, Re, init, a)
        except Exception as e:  # noqa: BLE001 - one failed run must not stop the airfoil
            rec, fields, logs = ({"alpha": al, "Re": Re, "status": "failed", "error": f"{type(e).__name__}: {e}",
                                  "traceback": traceback.format_exc(limit=3)}, None, [("failed", d / "log.solver")])
        rec.update(attempt=(old or {}).get("attempt", 1) + 1 if old else 1, iter_scale=a.iter_scale,
                   max_iter=a.max_iter, finished=time.strftime("%Y-%m-%d %H:%M:%S"), host=HOST, job=JOB)
        if old:
            rec["previous_status"] = old.get("status")
        log_event(root, af, f"run {name}: {rec['status']}"
                  + (f" (was {old.get('status')})" if old else "")
                  + (f"  C_l {rec['cl']:+.4f} C_d {rec['cd']:.4f}  {rec.get('iterations')} it" if rec["status"] in OK
                     else f"  {rec.get('error') or rec.get('transient_error') or ''}"))
        for tag, src in logs:
            if Path(src).exists():
                if src.suffix != ".gz":
                    gzip_logs(d)
                    src = Path(f"{src}.gz")
                shutil.move(str(src), log_dir / f"{name}.{tag}.log.gz")
        cp = rec.pop("cp", None)
        if rec["status"] in OK:
            U, p = fields
            np.savez_compressed(fdir / f"{name}.npz", u=U[:, 0].astype(np.float32), v=U[:, 1].astype(np.float32),
                                p=p.astype(np.float32), cp=cp, alpha=al, Re=Re, cl=rec["cl"], cd=rec["cd"],
                                status=rec["status"])
            prev = by_alpha[al] = (U, p)
        book["runs"][name] = rec
        cj.parent.mkdir(parents=True, exist_ok=True)
        tmp = cj.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(book, indent=1, default=float))
        os.replace(tmp, cj)
        print(f"  {af.name} {name}: {rec['status']}"
              + (f", C_l {rec['cl']:+.4f}, C_d {rec['cd']:.4f}, {rec['iterations']} it, {rec['seconds']:.0f} s"
                 if rec["status"] in OK else f" {rec.get('error', '')}"), flush=True)
    shutil.rmtree(d, ignore_errors=True)
    s = summarize(af, book)
    log_event(root, af, f"done: {s['runs']}")
    return s


def summarize(af, book):
    st = [r.get("status") for r in book.get("runs", {}).values()]
    return {"airfoil": af.name, "split": af.split, "status": "ok",
            "runs": {s: st.count(s) for s in sorted(set(st))}}


def make_sensors(af: Airfoil, a):
    root = Path(a.data_dir)
    out = root / "sensors" / f"{af.name}.npz"
    cj = root / "cases" / f"{af.name}.json"
    if not cj.exists():
        raise RuntimeError("no CFD results - run the 'simulate' step first")
    book = json.loads(cj.read_text())
    keys = [(al, Re) for Re, al in plan(af, a) if book["runs"].get(run_name(al, Re), {}).get("status") in OK]
    if out.exists() and not a.overwrite:
        s = np.load(out)
        if len(s["alpha"]) == len(keys):
            return {"airfoil": af.name, "split": af.split, "status": "ok", "sensor_runs": len(keys)}
    mesh = np.load(root / "mesh" / f"{af.name}.npz")
    P = af.outline()
    L = Lattice(P, a.sensor_samples)
    layouts = [make_layout(af.name, P, k, L) for k in range(a.n_layouts)]
    fields = []
    for al, Re in keys:
        f = np.load(root / "fields" / af.name / f"{run_name(al, Re)}.npz")
        fields.append((f["u"], f["v"]))
    save_sensors(out, af.name, layouts, keys, mesh["xy"].astype(float), fields, a.noise_levels)
    return {"airfoil": af.name, "split": af.split, "status": "ok", "sensor_runs": len(keys)}


# ======================================================================================
# Mesh convergence study
# ======================================================================================


def mesh_study_job(af, level, a):
    alpha, Re = C.MESH_STUDY_CASE
    s = C.MESH_LEVELS[level]
    foam = Foam(a.foam_prefix)
    d = Path(a.work_dir) / "meshstudy" / f"{af.name}_{level}"
    t0 = time.time()
    try:
        cc, patches, mesh_ok = build_mesh(d, af.outline(), a.fine * s, a.far * s, foam)
        wall = wall_geometry(cc, patches["obstacle"])
        rec, _, _ = run_case(foam, d, cc, wall, alpha, Re, None, a)
        rec.pop("cp", None)
        rec.update(n_cells=int(len(cc)), checkmesh_ok=mesh_ok)
    except Exception as e:  # noqa: BLE001
        rec = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
    shutil.rmtree(d, ignore_errors=True)
    rec.update(airfoil=af.name, naca=af.code, level=level, fine=a.fine * s, far=a.far * s,
               seconds=round(time.time() - t0, 1))
    return rec


def mesh_study(afs, a):
    pick = sorted(afs, key=lambda x: (x.t, x.m))
    step = max(1, len(pick) // C.MESH_STUDY_AIRFOILS)
    pick = pick[::step][:C.MESH_STUDY_AIRFOILS]
    jobs = [(af, lvl) for af in pick for lvl in C.MESH_LEVELS]
    print(f"mesh study: {len(pick)} airfoils x {len(C.MESH_LEVELS)} levels at alpha {C.MESH_STUDY_CASE[0]}, "
          f"Re {C.MESH_STUDY_CASE[1]}", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for f in as_completed([ex.submit(mesh_study_job, af, lvl, a) for af, lvl in jobs]):
            r = f.result()
            out.append(r)
            print(f"  {r['airfoil']} {r['level']}: {r['status']} C_l {r.get('cl', float('nan')):+.4f} "
                  f"C_d {r.get('cd', float('nan')):.4f} ({r.get('n_cells', '-')} cells)", flush=True)
    levels = list(C.MESH_LEVELS)
    table = []
    for af in pick:
        r = {x["level"]: x for x in out if x["airfoil"] == af.name}
        row = {"airfoil": af.name, "naca": af.code}
        for lo, hi in zip(levels, levels[1:]):
            if r.get(lo, {}).get("status") in OK and r.get(hi, {}).get("status") in OK:
                for q in ("cl", "cd"):
                    row[f"{q}_change_{lo}_to_{hi}_%"] = 100 * abs(r[hi][q] - r[lo][q]) / max(abs(r[hi][q]), 1e-6)
        table.append(row)
    Path(a.data_dir).mkdir(parents=True, exist_ok=True)
    Path(a.data_dir, "mesh_study.json").write_text(json.dumps({"runs": out, "changes": table}, indent=1, default=float))
    print("change from 'medium' to 'fine' (accept the medium mesh when both are < 1 %):")
    for row in table:
        print(f"  {row['airfoil']} {row['naca']}: C_l {row.get('cl_change_medium_to_fine_%', float('nan')):.2f} %, "
              f"C_d {row.get('cd_change_medium_to_fine_%', float('nan')):.2f} %")


# ======================================================================================
# Index and check
# ======================================================================================


def load_modes(root):
    """{batch: {"re_mode": "split" | "random", "n_re": n}} from batch_modes.json."""
    f = Path(root) / "batch_modes.json"
    return {int(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}


def resolve_modes(pool, a, root, selected, record):
    """Apply each batch's Re mode to the airfoils (in place).
    Without --re-mode the saved mode of a batch is used (fixed-Re split if none is saved), so reruns,
    retries, sensors, index and status need no flag. With --re-mode the selected batches get that mode;
    when the step simulates (`record`) it is saved, and changing the mode of a batch that already has
    results needs --overwrite."""
    modes = load_modes(root)
    on_disk = set(batches_on_disk(root))
    if a.re_mode == "random":
        bad = sorted(set(selected) - set(C.RANDOM_RE_BATCHES))
        if bad:
            raise SystemExit(f"--random-re is for batches {list(C.RANDOM_RE_BATCHES)} only, not {bad} "
                             "(batch 0 keeps the fixed-Re 60/20/20 design)")
    for b in selected:
        saved = modes.get(b) or ({"re_mode": "split"} if b in on_disk else None)
        if a.re_mode is None:
            want = saved or {"re_mode": "split"}
        elif a.re_mode == "random":
            n = a.n_re or (saved or {}).get("n_re") or C.N_RANDOM_RE
            want = {"re_mode": "random", "n_re": n}
        else:
            want = {"re_mode": "split"}
        if record and saved is not None and saved != want and not a.overwrite:
            raise SystemExit(f"batch {b} already has results with {saved}; to redo it as {want} add --overwrite")
        modes[b] = want
    for af in pool:
        m = modes.get(af.batch)
        if m and m["re_mode"] == "random":
            af.set_random_re(m["n_re"])
    if record and selected:
        root.mkdir(parents=True, exist_ok=True)
        (root / "batch_modes.json").write_text(json.dumps({str(k): v for k, v in sorted(modes.items())}, indent=1))
        save_list(pool, root)                       # airfoils.json / .csv show the splits and Re in use
    return modes


def batches_on_disk(root):
    """Batches with at least one airfoil that was started (cases/<afl>.json or status/<afl>.json)."""
    names = {f.stem for f in (Path(root) / "cases").glob("afl_*.json")}
    names |= {f.stem for f in (Path(root) / "status").glob("afl_*.json")}
    return sorted({a.batch for a in all_airfoils() if a.name in names})


def write_index(afs, a):
    root = Path(a.data_dir)
    rows = []
    for af in afs:
        cj = root / "cases" / f"{af.name}.json"
        book = json.loads(cj.read_text()) if cj.exists() else {"runs": {}}
        for Re, al in plan(af, a):
            name = run_name(al, Re)
            r = book["runs"].get(name, {})
            res = r.get("final_residuals", {})
            rows.append({"airfoil": af.name, "batch": af.batch, "split": af.split, "re_mode": af.re_mode,
                         "naca": af.code,
                         "m": af.m, "p": af.p, "t": af.t,
                         "alpha": al, "Re": Re, "status": r.get("status", "missing"), "iterations": r.get("iterations"),
                         "res_Ux": res.get("Ux"), "res_Uy": res.get("Uy"), "res_p": res.get("p"),
                         "cl": r.get("cl"), "cd": r.get("cd"), "seconds": r.get("seconds"),
                         "file": f"fields/{af.name}/{name}.npz" if r.get("status") in OK else "",
                         "error": r.get("error") or r.get("transient_error")})
    _write_csv(root / "index.csv", rows)
    count = {}
    for r in rows:
        c = count.setdefault(f"batch_{r['batch']}", {}).setdefault(r["split"], {})
        c[r["status"]] = c.get(r["status"], 0) + 1
    man = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "batches": sorted({r["batch"] for r in rows}),
           "planned": len(rows), "usable": sum(r["status"] in OK for r in rows), "by_batch": count}
    _write_text(root / "manifest.json", json.dumps(man, indent=2))
    return man


def check(afs, a):
    from sensors import load_sensors
    root, problems, n_ok, n_plan = Path(a.data_dir), {}, 0, 0
    for af in afs:
        try:
            book = json.loads((root / "cases" / f"{af.name}.json").read_text())
            mesh = np.load(root / "mesh" / f"{af.name}.npz")
            N = len(mesh["xy"])
            for Re, al in plan(af, a):
                n_plan += 1
                r = book["runs"].get(run_name(al, Re))
                if r is None:
                    raise RuntimeError(f"{run_name(al, Re)} not run")
                if r["status"] in OK:
                    f = np.load(root / "fields" / af.name / f"{run_name(al, Re)}.npz")
                    assert f["u"].shape == (N,) and np.isfinite(f["u"]).all() and np.isfinite(f["p"]).all()
                    if a.step_sensors:
                        s = load_sensors(root / "sensors" / f"{af.name}.npz", al, Re, 0, C.DEFAULT_NOISE)
                        assert s["u"].shape == (C.N_SENSORS,) and np.isfinite(s["u"]).all()
                    n_ok += 1
        except FileNotFoundError as e:
            problems[af.name] = f"missing {Path(e.filename).name}"
        except Exception as e:  # noqa: BLE001
            problems[af.name] = str(e) or type(e).__name__
    print(f"{n_ok}/{n_plan} planned runs usable; {len(afs) - len(problems)}/{len(afs)} airfoils complete")
    for k, v in problems.items():
        print(f"  {k}: {v}")
    plot_cl_alpha(afs, a)
    return not problems


def plot_cl_alpha(afs, a, n=6):
    """C_l against angle for a few airfoils per split: the curves should be smooth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(a.data_dir)
    pick = [x for s in ("train", "val", "test", "none") for x in [y for y in afs if y.split == s][:n // 3 or 1]]
    fig, axes = plt.subplots(1, max(1, len(pick)), figsize=(3.2 * max(1, len(pick)), 3), squeeze=False)
    for ax, af in zip(axes[0], pick):
        cj = root / "cases" / f"{af.name}.json"
        if not cj.exists():
            continue
        runs = json.loads(cj.read_text())["runs"]
        for Re in sorted({r["Re"] for r in runs.values()}):
            pts = sorted((r["alpha"], r["cl"], r["status"]) for r in runs.values() if r["Re"] == Re and r["status"] in OK)
            if pts:
                al, cl, st = zip(*pts)
                ax.plot(al, cl, "-o", ms=3, label=f"Re {Re}")
                tm = [(x, y) for x, y, s in pts if s == "transient_mean"]
                if tm:
                    ax.plot(*zip(*tm), "kx", ms=6)
        ax.set_title(f"{af.name} {af.code} ({af.split})", fontsize=8)
        ax.set_xlabel("alpha [deg]")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("C_l  (x = time-averaged)")
    for ax in axes[0]:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6)
            break
    fig.tight_layout()
    fig.savefig(root / "cl_alpha.png", dpi=100)
    plt.close(fig)


# ======================================================================================
# Driver
# ======================================================================================


def job(step, af, a):
    rec = {"airfoil": af.name, "split": af.split}
    root, t0, stage = Path(a.data_dir), time.time(), "start"
    try:
        if step in ("simulate", "all"):
            stage = "simulate"
            rec.update(simulate(af, a))
        if step in ("sensors", "all"):
            stage = "sensors"
            rec.update(make_sensors(af, a))
        stage = "done"
        rec.setdefault("status", "ok")
    except Exception as e:  # noqa: BLE001 - one failed airfoil must not stop the others
        stage = getattr(e, "stage", stage)
        rec.update(status="failed", stage=stage, error=str(e) if isinstance(e, StageError) else f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc(limit=3))
        log_event(root, af, f"PIPELINE FAILED in {stage}: {rec['error']}")
    try:
        write_status(root, af, rec, a, stage, time.time() - t0)
    except Exception as e:  # noqa: BLE001 - tracking must never break the run
        print(f"  {af.name}: could not write status ({e})", flush=True)
    return rec


# ======================================================================================
# Airfoil status table and retry list
# ======================================================================================

OUTCOMES = ("converged", "not_converged", "pipeline_failed", "incomplete", "not_started")


def airfoil_status(af, a):
    """One row per airfoil: outcome and run counts.
        converged        every planned run usable (converged / settled / transient_mean)
        not_converged    no failures, but runs that never converged (dropped)
        pipeline_failed  the airfoil's last job failed (mesh, sensors, ...) or a run crashed (failed)
        incomplete       started, but planned runs are missing (e.g. the job hit its time limit)
        not_started      no results and no attempt recorded"""
    root = Path(a.data_dir)
    cj, sj = root / "cases" / f"{af.name}.json", root / "status" / f"{af.name}.json"
    book = json.loads(cj.read_text()) if cj.exists() else {"runs": {}}
    st = json.loads(sj.read_text()) if sj.exists() else {}
    last = st.get("last", {})
    counts = dict.fromkeys(("converged", "settled", "transient_mean", "dropped", "failed", "missing"), 0)
    not_ok = []
    for Re, al in plan(af, a):
        name = run_name(al, Re)
        s = book["runs"].get(name, {}).get("status", "missing")
        counts[s] = counts.get(s, 0) + 1
        if s not in OK:
            not_ok.append(f"{name}:{s}")
    sens = root / "sensors" / f"{af.name}.npz"
    if not sens.exists():
        sensors = "no"
    else:
        sensors = "yes" if len(np.load(sens)["alpha"]) == sum(counts[s] for s in OK) else "stale"
    if not cj.exists() and not st:
        outcome = "not_started"
    elif last.get("result") == "failed" or counts["failed"]:
        outcome = "pipeline_failed"
    elif counts["missing"]:
        outcome = "incomplete"
    elif counts["dropped"]:
        outcome = "not_converged"
    else:
        outcome = "converged"
    first_err = next((r.get("error") for r in book["runs"].values() if r.get("status") == "failed"), None)
    return {"airfoil": af.name, "batch": af.batch, "split": af.split, "re_mode": af.re_mode, "outcome": outcome,
            "planned": len(plan(af, a)), **counts, "sensors": sensors,
            "failed_stage": last.get("stage") if last.get("result") == "failed" else ("run" if counts["failed"] else ""),
            "error": (last.get("error") if last.get("result") == "failed" else None) or first_err or "",
            "attempts": len(st.get("history", [])), "last_update": last.get("time", ""), "last_job": last.get("job", ""),
            "last_host": last.get("host", ""), "runs_not_ok": " ".join(not_ok)}


def _write_text(path, text):
    """Atomic write (several Slurm tasks may rewrite the same summary file at the same time)."""
    tmp = Path(path).with_name(f".{Path(path).name}.{HOST}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _write_csv(path, rows):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]) if rows else ["airfoil"])
    w.writeheader()
    w.writerows(rows)
    _write_text(path, buf.getvalue())


def write_status_table(afs, a, quiet=False, write=True):
    """status.csv (one row per airfoil) and status_summary.txt (counts per batch + the problem airfoils).
    write=False only prints (used when the selection is a subset, so the full table is not overwritten)."""
    root = Path(a.data_dir)
    rows = [airfoil_status(af, a) for af in afs]
    root.mkdir(parents=True, exist_ok=True)
    if write:
        _write_csv(root / "status.csv", rows)
    lines = [f"dataset status  {time.strftime('%Y-%m-%d %H:%M:%S')}  ({root})", ""]
    head = f"{'batch':>5}  {'airfoils':>8}  " + "  ".join(f"{o:>15}" for o in OUTCOMES) + "   runs usable"
    lines.append(head)
    for b in sorted({r["batch"] for r in rows}):
        rb = [r for r in rows if r["batch"] == b]
        usable = sum(r[s] for r in rb for s in OK)
        lines.append(f"{b:>5}  {len(rb):>8}  " + "  ".join(f"{sum(r['outcome'] == o for r in rb):>15}" for o in OUTCOMES)
                     + f"   {usable}/{sum(r['planned'] for r in rb)}")
    run_tot = {s: sum(r[s] for r in rows) for s in ("converged", "settled", "transient_mean", "dropped", "failed", "missing")}
    lines += ["", "runs: " + ", ".join(f"{k} {v}" for k, v in run_tot.items()), progress_line(afs, rows, a), ""]
    for o in ("pipeline_failed", "not_converged", "incomplete"):
        bad = [r for r in rows if r["outcome"] == o]
        if bad:
            lines.append(f"{o} ({len(bad)}):")
            for r in bad:
                why = r["error"] or r["runs_not_ok"]
                lines.append(f"  {r['airfoil']}  batch {r['batch']}  {r['failed_stage'] or ''}  {why[:160]}")
            lines.append("")
    no_sens = [r["airfoil"] for r in rows if r["outcome"] == "converged" and r["sensors"] != "yes"]
    if no_sens:
        lines.append(f"converged but sensors missing or stale ({len(no_sens)}): {' '.join(no_sens)}")
    text = "\n".join(lines) + "\n"
    if write:
        _write_text(root / "status_summary.txt", text)
    if not quiet:
        print(text, end="")
    return rows


def progress_line(afs, rows, a, window_h=1.0):
    """Runs usable so far, runs finished in the last hour, and the time left at that rate."""
    root, now, recent = Path(a.data_dir), time.time(), 0
    for af in afs:
        cj = root / "cases" / f"{af.name}.json"
        if not cj.exists():
            continue
        for r in json.loads(cj.read_text()).get("runs", {}).values():
            try:
                if now - time.mktime(time.strptime(r.get("finished", ""), "%Y-%m-%d %H:%M:%S")) <= window_h * 3600:
                    recent += 1
            except ValueError:
                pass
    planned = sum(r["planned"] for r in rows)
    usable = sum(r[s] for r in rows for s in OK)
    left = planned - usable - sum(r["dropped"] for r in rows)
    line = f"progress: {usable}/{planned} runs usable ({100 * usable / max(planned, 1):.1f} %), {left} to go; " \
           f"{recent} finished in the last hour"
    if recent and left:
        line += f" -> about {left / recent:.1f} h left at that rate"
    return line


def retry_list(afs, a):
    """Airfoils that were started and still have runs in --retry, missing runs, or a failed last job."""
    out = []
    for af in afs:
        r = airfoil_status(af, a)
        if r["outcome"] == "not_started":
            continue
        if r["outcome"] in ("pipeline_failed", "incomplete") or any(r.get(s, 0) for s in a.retry):
            out.append(af.name)
    return out


def main():
    ap = argparse.ArgumentParser(description="OpenFOAM ground truth and sensor data for the 400-airfoil study "
                                             f"({C.N_BATCHES} batches of {C.BATCH_SIZE}).",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("step", nargs="?", default="all",
                    choices=["all", "simulate", "sensors", "meshstudy", "index", "check", "list", "status",
                             "retrylist"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--work-dir", help="where cases run (node-local scratch is fastest); default <data-dir>/work")
    ap.add_argument("--foam-prefix", default=os.environ.get("FOAM_PREFIX", ""))
    ap.add_argument("--batch", type=int, nargs="+",
                    help=f"batch(es) of {C.BATCH_SIZE} airfoils, 0-{C.N_BATCHES - 1} (batch b = afl_{{b}}00-afl_{{b}}99). "
                         "Default: 0 for simulate/sensors/all/meshstudy, all for list, "
                         "those on disk for index/check/status/retrylist")
    ap.add_argument("--only", nargs="+", help="only these airfoils, e.g. afl_000 afl_050 (any batch)")
    ap.add_argument("--re-mode", choices=["split", "random"],
                    help=f"'random' (batches {list(C.RANDOM_RE_BATCHES)} only): no train/val/test split, random Re in "
                         f"[{C.RE_RANDOM_MIN}, {C.RE_RANDOM_MAX}] per airfoil. Saved per batch in batch_modes.json the "
                         "first time the batch is simulated; later runs use the saved mode without this option")
    ap.add_argument("--random-re", dest="re_mode", action="store_const", const="random",
                    help="same as --re-mode random")
    ap.add_argument("--n-re", type=int, help=f"random-Re mode: Reynolds numbers per airfoil [{C.N_RANDOM_RE}]")
    ap.add_argument("--retry", nargs="+", default=[], choices=["failed", "dropped", "settled", "transient_mean"],
                    help="also redo runs with these statuses (missing runs are always run). failed = solver crashed, "
                         "dropped = never converged, settled = residuals stalled above 1e-6")
    ap.add_argument("--strict", action="store_true",
                    help="status: exit with code 1 if any selected airfoil failed, did not converge or is incomplete")
    ap.add_argument("--iter-scale", type=float, default=1.0,
                    help="multiply the SIMPLE iteration limit (MAX_ITER), e.g. for retries")
    ap.add_argument("--split", choices=["train", "val", "test", "none"],
                    help="only the airfoils of one split ('none' = random-Re batches)")
    ap.add_argument("--shard", help="K/N: every N-th airfoil starting at K (Slurm array tasks)")
    ap.add_argument("--jobs", type=int, default=1, help="airfoils run in parallel (each OpenFOAM run is serial)")
    ap.add_argument("--overwrite", action="store_true", help="redo runs that already have results")
    ap.add_argument("--quick", action="store_true", help="coarse mesh, 2 angles, 2 Re, short runs: pipeline test")
    ap.add_argument("--mesh-scale", type=float, default=1.0,
                    help="scale MESH_FINE and MESH_FAR (set from the mesh study, e.g. 1.5)")
    ap.add_argument("--no-transient", dest="transient", action="store_false",
                    help="drop runs that do not settle instead of rerunning them with pimpleFoam")
    ap.add_argument("--layouts", dest="n_layouts", type=int, default=C.N_LAYOUTS)
    ap.add_argument("--noise-levels", type=float, nargs="+", default=list(C.NOISE_LEVELS))
    a = ap.parse_args()
    a.work_dir = a.work_dir or str(Path(a.data_dir) / "work")
    a.transient = a.transient and C.TRANSIENT
    a.step_sensors = (Path(a.data_dir) / "sensors").is_dir()
    q = C.QUICK if a.quick else {}
    a.fine, a.far = q.get("fine", C.MESH_FINE * a.mesh_scale), q.get("far", C.MESH_FAR * a.mesh_scale)
    a.max_iter, a.write_every = q.get("max_iter", C.MAX_ITER), q.get("write_every", C.WRITE_EVERY)
    a.max_iter = max(1, int(round(a.max_iter * a.iter_scale)))
    a.alphas = q.get("alphas", C.ALPHAS_DEG)
    a.t_transient, a.t_average_from = q.get("t_transient", C.T_TRANSIENT), q.get("t_average_from", C.T_AVERAGE_FROM)
    a.sensor_samples, a.surface_points = q.get("sensor_samples", C.SENSOR_SAMPLES), C.SURFACE_POINTS

    pool = all_airfoils()
    root = Path(a.data_dir)
    if a.only:                                  # named airfoils, whatever their batch
        unknown = set(a.only) - {x.name for x in pool}
        if unknown:
            raise SystemExit(f"unknown airfoils: {' '.join(sorted(unknown))}")
        selected = sorted({x.batch for x in pool if x.name in a.only})
    else:
        if a.batch is None:
            if a.step == "list":
                a.batch = list(range(C.N_BATCHES))
            elif a.step in ("index", "check", "status", "retrylist"):
                a.batch = batches_on_disk(root) or [0]
            else:
                a.batch = [0]
        selected = sorted(set(a.batch))
        batch_airfoils(selected)                # validates the batch numbers
    # Re mode per batch (saved in batch_modes.json); recorded when a batch is simulated
    resolve_modes(pool, a, root, selected, record=a.step in ("simulate", "all"))
    if not (root / "airfoils.json").exists() or a.step == "list":
        save_list(pool, root)
        preview(pool, root / "airfoils.png")
    afs = [x for x in pool if x.name in a.only] if a.only else [x for x in pool if x.batch in selected]
    if a.split:
        afs = [x for x in afs if x.split == a.split]
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        afs = afs[k::n]

    if a.step == "list":
        for x in afs:
            print(f"{x.name}  batch {x.batch}  {x.split:5s}  {x.code}  m {x.m:.4f} p {x.p:.3f} t {x.t:.4f}  "
                  f"Re {' '.join(map(str, x.reynolds()))}  {len(plan(x, a))} runs")
        print(f"{len(afs)} airfoils in batch(es) {sorted({x.batch for x in afs})} "
              f"({', '.join(f'{s} {sum(x.split == s for x in afs)}' for s in ('train', 'val', 'test', 'none') if any(x.split == s for x in afs))}), "
              f"{sum(len(plan(x, a)) for x in afs)} runs")
        return
    if a.step == "index":
        man = write_index(afs, a)
        print(f"index (batches {man['batches']}): {man['usable']}/{man['planned']} runs usable; "
              f"{json.dumps(man['by_batch'])}")
        write_status_table(afs, a, quiet=True, write=not (a.only or a.shard or a.split))
        return
    if a.step == "status":
        full = not (a.only or a.shard or a.split)
        rows = write_status_table(afs, a, write=full)
        if full:
            print(f"-> {root / 'status.csv'}, {root / 'status_summary.txt'}")
        bad = [r["airfoil"] for r in rows if r["outcome"] in ("pipeline_failed", "not_converged", "incomplete")]
        if a.strict and bad:
            print(f"STRICT: {len(bad)} airfoil(s) not finished cleanly: {' '.join(bad)}")
            sys.exit(1)
        return
    if a.step == "retrylist":                     # airfoils to retry, one per line (stdout); summary on stderr
        names = retry_list(afs, a)
        print("\n".join(names))
        print(f"{len(names)} of {len(afs)} airfoils need a retry (retry {a.retry or 'missing/failed jobs only'})",
              file=sys.stderr)
        return
    if a.step == "check":
        sys.exit(0 if check(afs, a) else 1)
    if a.step == "meshstudy":
        Foam(a.foam_prefix)
        mesh_study(afs, a)
        return

    if a.step != "sensors":
        Foam(a.foam_prefix)                       # fail early if OpenFOAM is missing
    print(f"{a.step}: batch(es) {sorted({x.batch for x in afs})}, {len(afs)} airfoils, "
          f"{sum(len(plan(x, a)) for x in afs)} runs, {a.jobs} airfoils at a time"
          f"{' [quick]' if a.quick else ''}"
          f"{f'  retry {a.retry}' if a.retry else ''}{f'  iterations x{a.iter_scale:g}' if a.iter_scale != 1 else ''}",
          flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(job, a.step, x, a) for x in afs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            head = f"[{i}/{len(afs)}] {r['airfoil']} ({r['split']}):"
            if r["status"] != "ok":
                print(f"{head} PIPELINE FAILED in {r.get('stage')} - {r['error']}", flush=True)
            else:
                print(f"{head} {r.get('runs', '')} {('sensors for ' + str(r['sensor_runs']) + ' runs') if 'sensor_runs' in r else ''}",
                      flush=True)
    if Path(a.work_dir).is_dir() and not any(Path(a.work_dir).iterdir()):
        Path(a.work_dir).rmdir()
    done_batches = set(batches_on_disk(root) or [0])
    on_disk = [x for x in pool if x.batch in done_batches]
    man = write_index(on_disk, a)
    print(f"done in {(time.time() - t0) / 60:.1f} min; index (batches {man['batches']}): "
          f"{man['usable']}/{man['planned']} runs usable")
    rows = write_status_table(on_disk, a, quiet=True)
    mine = {x.name for x in afs}
    count = {o: sum(r["outcome"] == o for r in rows if r["airfoil"] in mine) for o in OUTCOMES}
    print(f"these {len(afs)} airfoils: " + ", ".join(f"{k} {v}" for k, v in count.items() if v)
          + f"  (all airfoils: {root / 'status_summary.txt'})")


if __name__ == "__main__":
    main()