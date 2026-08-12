from typing import Dict, List

import numpy as np


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def build_risk_flags(features: Dict[str, float]) -> List[str]:
    flags = []
    if features.get("hydrophobic_fraction", 0.0) >= 0.45:
        flags.append("high_hydrophobic_fraction")
    if features.get("local_hydro_max", 0.0) >= 2.5:
        flags.append("local_hydrophobic_hotspot")
    if features.get("hotspot_count", 0.0) >= 2:
        flags.append("multiple_hydrophobic_hotspots")
    if features.get("low_complexity_fraction", 0.0) >= 0.15:
        flags.append("low_complexity_region")
    if features.get("aromatic_fraction", 0.0) >= 0.12:
        flags.append("aromatic_rich")
    if features.get("charge_asymmetry", 0.0) >= 0.25:
        flags.append("charge_asymmetry")
    if features.get("noncanonical_fraction", 0.0) > 0:
        flags.append("noncanonical_residues")
    return flags


def estimate_confidence(features: Dict[str, float], cfg: Dict) -> float:
    min_length = float(cfg.get("min_length", 20))
    noncanonical_penalty = float(cfg.get("noncanonical_penalty", 0.35))
    extreme_hydrophobicity = float(cfg.get("extreme_hydrophobicity", 2.5))
    extreme_low_complexity = float(cfg.get("extreme_low_complexity", 0.15))

    length = float(features.get("length", 0.0))
    noncanonical = float(features.get("noncanonical_fraction", 0.0))
    local_hydro_max = float(features.get("local_hydro_max", 0.0))
    low_complexity = float(features.get("low_complexity_fraction", 0.0))

    score = 1.0
    if length < min_length:
        score *= max(length / max(min_length, 1.0), 0.2)
    score *= max(0.0, 1.0 - noncanonical_penalty * noncanonical)
    if local_hydro_max > extreme_hydrophobicity:
        score *= 0.85
    if low_complexity > extreme_low_complexity:
        score *= 0.90
    return _clip01(score)
