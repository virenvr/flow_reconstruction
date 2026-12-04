"""Shared helpers: paths, seeding, run IDs, run folders, lineage and environment capture.

Every path in the project resolves through this module, so nothing is hard-coded elsewhere.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- paths
def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def processed_dir(cfg: dict) -> Path:
    return resolve_path(cfg["data"]["processed_dir"])


def re_folder(cfg: dict, re: float) -> Path:
    """Folder holding every processed case at one Reynolds number."""
    return processed_dir(cfg) / f"Re_{format_re(re)}"


def format_re(re: float) -> str:
    return str(int(re)) if float(re).is_integer() else str(re).replace(".", "p")


def case_filename(airfoil: str, aoa: float) -> str:
    """Processed case file inside Re_<re>/: case_afl_012_a+08.npz (generator angle naming)."""
    return f"case_{airfoil}_a{int(round(aoa)):+03d}.npz"


def logs_root(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["logs_dir"])


def outputs_root(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["outputs_dir"])


# ----------------------------------------------------------------------------- runs
def make_run_id(model: str, tag: str, seed: int | None = None) -> str:
    """``YYYYMMDD-HHMMSS_<model>_<tag>`` (microsecond suffix avoids collisions in pilots)."""
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rid = f"{stamp}_{model}_{tag}"
    if seed is not None and not tag.endswith(f"_s{seed}"):
        rid += f"_s{seed}"
    return rid


def unique_run_id(cfg: dict, model: str, tag: str, seed: int | None = None) -> str:
    rid = make_run_id(model, tag, seed)
    base, k = rid, 1
    while (logs_root(cfg) / rid).exists() or (outputs_root(cfg) / rid).exists():
        rid = f"{base}-{k}"
        k += 1
    return rid


def run_dirs(cfg: dict, run_id: str, create: bool = True, outputs: bool = True) -> dict[str, Path]:
    """Log folder and output sub-folders for one run."""
    out = outputs_root(cfg) / run_id
    dirs = {
        "logs": logs_root(cfg) / run_id,
        "outputs": out,
        "checkpoints": out / "checkpoints",
        "plots": out / "plots",
        "failure_analysis": out / "failure_analysis",
        "pilot": out / "pilot",
        "results": out / "results",
        "diagnostics": out / "diagnostics",
    }
    if create:
        dirs["logs"].mkdir(parents=True, exist_ok=True)
        if outputs:
            for key in ("checkpoints", "plots", "results", "diagnostics"):
                dirs[key].mkdir(parents=True, exist_ok=True)
    return dirs


def find_run(cfg: dict, run_id: str) -> dict[str, Path]:
    """Locate an existing run; raise if it has no log folder."""
    dirs = run_dirs(cfg, run_id, create=False)
    if not dirs["logs"].exists():
        raise FileNotFoundError(f"No log folder for run {run_id!r} at {dirs['logs']}")
    return dirs


# ----------------------------------------------------------------------------- seeding
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # data-only scripts may run without torch
        pass


def get_device(cfg: dict):
    import torch

    want = cfg.get("training", {}).get("device", "auto")
    if want == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if want.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    if want == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device(want)


# ----------------------------------------------------------------------------- json
def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def save_json(obj: Any, path: str | Path) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r") as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------- lineage / env
def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10)
        commit = out.stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def write_lineage(log_dir: Path, run_id: str, cfg: dict, parent_run_id: str | None = None,
                  extra: dict | None = None) -> None:
    lineage = {
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "tag": cfg.get("experiment_tag"),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_sources": cfg.get("_sources", {}),
        "command": " ".join(sys.argv),
    }
    lineage.update(extra or {})
    save_json(lineage, log_dir / "lineage.json")


def capture_env(log_dir: Path) -> None:
    lines = [f"python: {sys.version.split()[0]}", f"platform: {platform.platform()}",
             f"git_commit: {git_commit()}"]
    try:
        import torch

        lines += [f"torch: {torch.__version__}", f"cuda_available: {torch.cuda.is_available()}"]
        if torch.cuda.is_available():
            lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
    except ImportError:
        lines.append("torch: not installed")
    for mod in ("numpy", "scipy", "pandas", "matplotlib", "yaml"):
        try:
            lines.append(f"{mod}: {__import__(mod).__version__}")
        except Exception:
            pass
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                text=True, timeout=60).stdout
        lines += ["", "# pip freeze", freeze]
    except Exception:
        pass
    (log_dir / "env.txt").write_text("\n".join(lines))


def init_run(cfg: dict, tag: str, model: str = "pinn", parent_run_id: str | None = None,
             seed: int | None = None, run_id: str | None = None, extra_lineage: dict | None = None,
             outputs: bool = True):
    """Create a run: ID, folders, logger, saved config, lineage and env. Returns (run_id, dirs, logger)."""
    from src.config import save_config
    from src.logger import setup_logger

    cfg["experiment_tag"] = tag
    run_id = run_id or unique_run_id(cfg, model, tag, seed)
    dirs = run_dirs(cfg, run_id, outputs=outputs)
    logger = setup_logger(run_id, dirs["logs"])
    save_config(cfg, dirs["logs"] / "config.yaml")
    write_lineage(dirs["logs"], run_id, cfg, parent_run_id, extra_lineage)
    capture_env(dirs["logs"])
    logger.info("Run %s initialised (tag=%s, parent=%s)", run_id, tag, parent_run_id)
    return run_id, dirs, logger
