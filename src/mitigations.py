"""Failure mode -> candidate mitigation registry. Each candidate is one override YAML in
``configs/mitigations/``; mitigations are config switches, never forks of train.py."""
from __future__ import annotations

from dataclasses import dataclass

from src.config import deep_merge, load_yaml
from src.utils import resolve_path

MITIGATION_DIR = "configs/mitigations"


@dataclass(frozen=True)
class Candidate:
    name: str
    override: str            # file in configs/mitigations
    targets: tuple[str, ...]  # failure modes it addresses
    target_metric: str       # metric it should improve (pilot "targeted" score; lower is better)
    conditioned_only: bool = False

    @property
    def path(self) -> str:
        return f"{MITIGATION_DIR}/{self.override}"


CANDIDATES: dict[str, Candidate] = {c.name: c for c in [
    Candidate("fourier_features", "fourier_features.yaml", ("spectral_bias",), "val_error_high_freq"),
    Candidate("fourier_features_s1", "fourier_features_s1.yaml", ("spectral_bias",), "val_error_high_freq"),
    Candidate("fourier_features_s10", "fourier_features_s10.yaml", ("spectral_bias",), "val_error_high_freq"),
    Candidate("ntk_weighting", "ntk_weighting.yaml", ("gradient_pathology", "ntk_ill_conditioning"), "grad_norm_ratio"),
]}

# The fixes studied: NTK-based loss weighting and random Fourier features (sigma = 5; s1 / s10 are the
# sigma sweep). Other failure modes are still diagnosed and reported, but have no candidate fix.
GUIDE_FIXES = ["ntk_weighting", "fourier_features"]

MODE_DESCRIPTIONS = {
    "high_re_failure": "Error and residual grow with Re (thinner boundary layers, larger gradients)",
    "poor_re_generalization": "Validation (held-out Re) error well above training-Re error",
    "hard_aoa": "Error concentrated at extreme angles (separation)",
    "hard_geometry": "Error concentrated on thick / strongly cambered shapes",
    "gradient_pathology": "One loss term dominates the parameter gradients",
    "ntk_ill_conditioning": "Large max/min NTK eigenvalue ratio",
    "localized_failure": "Error concentrated near the wall / edges",
    "spectral_bias": "Residual / error energy at high wavenumbers (missing sharp features)",
    "bc_violation": "No-slip or far-field residual above threshold",
    "sensor_overfitting": "Sensors fitted but field error high (data-physics conflict)",
    "under_observed": "Error grows with distance from the nearest sensor",
    "continuity_error": "Continuity residual large relative to the momentum residual",
    "optimizer_stall": "Loss stops falling in the last part of Adam",
}


def candidates_for(mode: str, conditioned: bool) -> list[Candidate]:
    return [c for c in CANDIDATES.values() if mode in c.targets and (conditioned or not c.conditioned_only)]


def select_candidates(failure_modes: dict, max_candidates: int, conditioned: bool,
                      exclude_active: dict | None = None) -> list[Candidate]:
    """Candidates for triggered modes, ranked by the mode's severity (value / threshold).
    Candidates whose override is already active in the baseline config are skipped."""
    triggered = sorted(((m, v) for m, v in failure_modes.items() if v.get("triggered")),
                       key=lambda mv: -mv[1].get("severity", 0))
    chosen: list[Candidate] = []
    for mode, _ in triggered:
        for cand in candidates_for(mode, conditioned):
            if cand in chosen:
                continue
            if exclude_active is not None and is_active(cand, exclude_active):
                continue
            chosen.append(cand)
            break                                   # best candidate per mode first
    for mode, _ in triggered:                        # then fill with second choices
        for cand in candidates_for(mode, conditioned):
            if len(chosen) >= max_candidates:
                break
            if cand not in chosen and not (exclude_active is not None and is_active(cand, exclude_active)):
                chosen.append(cand)
    return chosen[:max_candidates]


def override_dict(cand: Candidate) -> dict:
    return load_yaml(resolve_path(cand.path))


def is_active(cand: Candidate, cfg: dict) -> bool:
    """True if applying the override would not change ``cfg``."""
    return deep_merge(cfg, override_dict(cand)) == cfg


def combine(cands: list[Candidate]) -> dict:
    out: dict = {}
    for c in cands:
        out = deep_merge(out, override_dict(c))
    return out


def check_registry() -> list[str]:
    """Missing override files (should be empty)."""
    return [c.path for c in CANDIDATES.values() if not resolve_path(c.path).exists()]
