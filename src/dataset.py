"""Case-level data access over ``data/processed``. A case is one (airfoil, angle, Re) with its sensors,
outline and (lazily loaded) CFD fields. Only ``evaluate.py`` may load test cases."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from src.cfd import RE_HELDOUT
from src.utils import load_json, processed_dir

COND_DIM = 5   # (m, p, t) code, alpha / 12 deg, Re / 1000


class TestSetAccessError(RuntimeError):
    """Raised when a script other than evaluate.py asks for test cases."""


@dataclass(eq=False)
class Case:
    airfoil: str                     # generator name, e.g. afl_012
    airfoil_id: int                  # pool index
    batch: int
    aoa: float
    re: float
    split: str                       # train / val / test / none (random-Re batch)
    path: str
    m: float
    p: float
    t: float
    shape_code: np.ndarray
    outline: np.ndarray
    sensor_xy: np.ndarray            # (25, 2) for the chosen layout
    sensor_uv: np.ndarray            # (25, 2) for the chosen layout and noise level
    sensor_std: np.ndarray           # (2,) std of the clean u and v over the sensors
    cl: float = np.nan
    cd: float = np.nan
    solve_time_s: float = np.nan
    extra: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.airfoil}_aoa{self.aoa:g}_Re{self.re:g}"

    @property
    def cond(self) -> np.ndarray:
        return np.concatenate([self.shape_code, [self.aoa / 12.0, self.re / 1000.0]]).astype(np.float32)


def load_cases_table(cfg: dict) -> pd.DataFrame:
    path = processed_dir(cfg) / "cases.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m src.data_prepare` first")
    return pd.read_csv(path)


def load_splits(cfg: dict) -> dict:
    return load_json(processed_dir(cfg) / "splits.json")


@lru_cache(maxsize=64)
def _airfoil_npz(pdir: str, airfoil: str) -> dict:
    with np.load(f"{pdir}/airfoils/{airfoil}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def airfoil_data(cfg: dict, airfoil: str) -> dict:
    return _airfoil_npz(str(processed_dir(cfg)), airfoil)


def _make_case(cfg: dict, row: pd.Series, layout: int, noise_level: float) -> Case:
    pdir = processed_dir(cfg)
    af = _airfoil_npz(str(pdir), row.airfoil)
    with np.load(pdir / row.path, allow_pickle=False) as f:
        levels = f["noise_levels"]
        k = int(np.argmin(np.abs(levels - noise_level)))
        if abs(levels[k] - noise_level) > 1e-9:
            raise ValueError(f"Noise level {noise_level} not in the dataset (have {levels.tolist()})")
        if layout >= f["sensor_uv"].shape[0]:
            raise ValueError(f"Sensor layout {layout} not in the dataset ({f['sensor_uv'].shape[0]} layouts)")
        sensor_uv = f["sensor_uv"][layout, k]
        sensor_std = f["sensor_uv_clean"][layout].std(axis=0)
    return Case(airfoil=row.airfoil, airfoil_id=int(row.airfoil_id), batch=int(row.batch), aoa=float(row.aoa),
                re=float(row.re), split=row.split, path=row.path, m=float(row.m), p=float(row.p), t=float(row.t),
                shape_code=af["shape_code"].astype(np.float32), outline=af["outline"].astype(np.float32),
                sensor_xy=af["sensor_positions"][layout].astype(np.float32), sensor_uv=sensor_uv.astype(np.float32),
                sensor_std=sensor_std.astype(np.float32), cl=float(row.get("cl", np.nan)),
                cd=float(row.get("cd", np.nan)), solve_time_s=float(row.get("solve_time_s", np.nan)))


def select_cases(cfg: dict, split: str | list[str], allow_test: bool = False,
                 airfoils: list[str] | None = None, re: list[float] | None = None,
                 aoa: list[float] | None = None, exclude_aoa: list[float] | None = None,
                 exclude_re: list[float] | None = None, layout: int | None = None,
                 noise_level: float | None = None, max_cases: int | None = None, seed: int = 0) -> list[Case]:
    """Filter ``cases.csv`` and build Case objects. Raises on test access unless ``allow_test``."""
    splits = [split] if isinstance(split, str) else list(split)
    if "test" in splits and not allow_test:
        raise TestSetAccessError("Test cases may only be loaded by src.evaluate (run once, at the end).")
    df = load_cases_table(cfg)
    df = df[df.split.isin(splits)]
    if airfoils is not None:
        df = df[df.airfoil.isin(airfoils)]
    if re is not None:
        df = df[np.isclose(df.re.to_numpy()[:, None], np.asarray(re, float)[None]).any(1)]
    if exclude_re:
        df = df[~np.isclose(df.re.to_numpy()[:, None], np.asarray(exclude_re, float)[None]).any(1)]
    if aoa is not None:
        df = df[np.isclose(df.aoa.to_numpy()[:, None], np.asarray(aoa, float)[None]).any(1)]
    if exclude_aoa:
        df = df[~np.isclose(df.aoa.to_numpy()[:, None], np.asarray(exclude_aoa, float)[None]).any(1)]
    if max_cases is not None and len(df) > max_cases:
        df = df.sample(n=max_cases, random_state=seed)
    layout = cfg["data"]["layout"] if layout is None else layout
    noise_level = cfg["data"]["noise_level"] if noise_level is None else noise_level
    return [_make_case(cfg, r, int(layout), float(noise_level)) for _, r in df.iterrows()]


def training_cases(cfg: dict) -> list[Case]:
    """Conditioned-model training set: training airfoils at the training Re, held-out angles removed;
    optionally the random-Re airfoils (split 'none'), minus any run at a validation / test Re."""
    held = cfg["data"].get("heldout_aoa")
    cases = select_cases(cfg, "train", exclude_aoa=held)
    if cfg["training"].get("use_random_re"):
        cases += select_cases(cfg, "none", exclude_aoa=held, exclude_re=list(RE_HELDOUT))
    return cases


def load_fields(cfg: dict, case: Case) -> dict[str, np.ndarray]:
    """Full CFD field (every cell centre) for scoring; never a training target."""
    af = airfoil_data(cfg, case.airfoil)
    with np.load(processed_dir(cfg) / case.path, allow_pickle=False) as f:
        u, v, p, cp = f["u"], f["v"], f["p"], f["cp"]
    return {"x": af["xy"][:, 0], "y": af["xy"][:, 1], "u": u, "v": v, "p": p, "wall_d": np.abs(af["sdf"]),
            "surf_x": af["wall_xy"][:, 0], "surf_y": af["wall_xy"][:, 1], "surf_p": 0.5 * cp}


class CaseSampler:
    """Draws batches of training cases: uniform, Re-balanced, hard-case weighted, with an optional
    Re curriculum (low Re first)."""

    def __init__(self, cases: list[Case], cfg: dict, rng: np.random.Generator):
        self.cases = cases
        self.rng = rng
        tcfg = cfg["training"]
        self.mode = tcfg.get("case_sampling", "uniform")
        self.curriculum = tcfg.get("re_curriculum", {})
        self.res = np.array([c.re for c in cases])
        base = np.ones(len(cases))
        if self.mode == "re_balanced":
            # random-Re cases have unique Re values: balance over Re bands instead of exact values
            bands = np.digitize(self.res, np.linspace(100, 1000, 10))
            vals, counts = np.unique(bands, return_counts=True)
            per = dict(zip(vals, counts))
            base = np.array([1.0 / per[b] for b in bands])
        elif self.mode == "hard_case":
            path = tcfg.get("hard_case_file")
            if not path:
                raise ValueError("case_sampling=hard_case needs training.hard_case_file")
            err = pd.read_csv(path)
            key = {(r.airfoil, float(r.aoa), float(r.re)): r.rel_l2_mean for _, r in err.iterrows()}
            med = float(np.nanmedian(list(key.values()))) if key else 1.0
            base = np.array([key.get((c.airfoil, c.aoa, c.re), med) for c in cases])
            base = np.clip(base / med, 0.5, 5.0)
        self.base = base / base.sum()

    def active_mask(self, it: int, total: int) -> np.ndarray:
        if not self.curriculum.get("enabled"):
            return np.ones(len(self.cases), bool)
        start = self.curriculum.get("start_fraction", 0.0) * total
        ramp = max(self.curriculum.get("ramp_fraction", 0.5) * total, 1)
        frac = np.clip((it - start) / ramp, 0.0, 1.0)
        cutoff = np.quantile(self.res, max(frac, 1e-9)) if frac < 1 else np.inf
        return self.res <= max(cutoff, self.res.min())

    def sample_indices(self, n: int, it: int, total: int) -> np.ndarray:
        w = self.base * self.active_mask(it, total)
        w = w / w.sum()
        n_eff = min(n, int((w > 0).sum()))
        return self.rng.choice(len(self.cases), size=n_eff, replace=False, p=w)

    def sample(self, n: int, it: int, total: int) -> list[Case]:
        return [self.cases[i] for i in self.sample_indices(n, it, total)]
