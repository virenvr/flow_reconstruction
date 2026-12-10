"""Bridge to the dataset generator in ``src/datagen`` (those files are used as they are, never edited).

The generator is a self-contained set of scripts that import each other as top-level modules
(``import config as C``), so this module puts ``src/datagen`` on ``sys.path`` and re-exports them:

    C   = datagen/config.py            Re sets, angles, domain, sensor and noise settings
    AF  = datagen/airfoils.py          the 400-airfoil pool, NACA outlines, inside / distance helpers
    SN  = datagen/sensors.py           load_sensors(), layouts
    GD  = datagen/generate_dataset.py  run naming, usable statuses, write_index

Everything the PINN pipeline knows about the study (Re values, angles, domain, sensor count, noise
levels) comes from ``C``, so there is one source of truth.

Generator output read here (``data.cfd_dir``, the generator's ``--data-dir`` / ``DATA_DIR``):
    airfoils.json, index.csv, mesh/<afl>.npz, fields/<afl>/<run>.npz, sensors/<afl>.npz, cases/<afl>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

DATAGEN = Path(__file__).resolve().parent.parent / "datagen"
if str(DATAGEN) not in sys.path:
    sys.path.insert(0, str(DATAGEN))

import airfoils as AF  # noqa: E402
import config as C  # noqa: E402
import generate_dataset as GD  # noqa: E402
import sensors as SN  # noqa: E402

from src.utils import resolve_path  # noqa: E402

OK_STATUS = tuple(GD.OK)                      # converged, settled, transient_mean
RE_TRAIN = tuple(float(r) for r in C.RE_TRAIN)
RE_HELDOUT = tuple(float(r) for r in C.RE_HELDOUT)
ALPHAS = tuple(float(a) for a in C.ALPHAS_DEG)
DOMAIN = {"x_min": C.DOMAIN[0][0], "x_max": C.DOMAIN[0][1], "y_min": C.DOMAIN[1][0], "y_max": C.DOMAIN[1][1]}
NOISE_LEVELS = tuple(float(x) for x in C.NOISE_LEVELS)
N_SENSORS = int(C.N_SENSORS)

run_name = GD.run_name                         # a+08_Re0400


def re_by_split(split: str) -> tuple[float, ...]:
    """Re values of a split (random-Re airfoils, split 'none', have their own per-airfoil values)."""
    return {"train": RE_TRAIN, "val": RE_HELDOUT, "test": RE_HELDOUT}.get(split, ())


def cfd_dir(cfg: dict) -> Path:
    return resolve_path(cfg["data"]["cfd_dir"])


def mesh_path(cfg: dict, airfoil: str) -> Path:
    return cfd_dir(cfg) / "mesh" / f"{airfoil}.npz"


def field_path(cfg: dict, airfoil: str, alpha: float, re: float) -> Path:
    return cfd_dir(cfg) / "fields" / airfoil / f"{run_name(alpha, re)}.npz"


def sensors_path(cfg: dict, airfoil: str) -> Path:
    return cfd_dir(cfg) / "sensors" / f"{airfoil}.npz"


def load_pool(cfg: dict) -> list:
    """The airfoils as the generator saved them (splits and random-Re mode included)."""
    path = cfd_dir(cfg) / "airfoils.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Point data.cfd_dir at the generator's --data-dir "
                                "(run `python generate_dataset.py list --data-dir <dir>` in src/datagen).")
    return [AF.from_dict(d) for d in json.loads(path.read_text())["airfoils"]]


def pool_table(cfg: dict) -> pd.DataFrame:
    rows = []
    for a in load_pool(cfg):
        rows.append({"airfoil": a.name, "airfoil_id": a.index, "batch": a.batch, "split": a.split,
                     "re_mode": a.re_mode, "naca": a.code, "m": a.m, "p": a.p, "t": a.t,
                     "m_code": a.shape_code[0], "p_code": a.shape_code[1], "t_code": a.shape_code[2]})
    return pd.DataFrame(rows)


def read_index(cfg: dict) -> pd.DataFrame:
    """The generator's index.csv: one row per planned run (status, C_l, C_d, time, field file)."""
    path = cfd_dir(cfg) / "index.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python generate_dataset.py index --data-dir <dir>` "
                                "in src/datagen after the CFD jobs finish.")
    return pd.read_csv(path)
