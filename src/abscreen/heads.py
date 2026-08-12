"""Intrinsic profile and local process heads on shared encoder features."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

from .encoder import EncodedSequence, window_mean


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -60, 60))
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class IntrinsicProfileNet:
    """Intrinsic solubility profile on shared phys channels."""

    # weights on [hydro_n, abs_charge, aromatic, disorder, beta]
    weights: np.ndarray = None  # type: ignore
    window: int = 7

    def __post_init__(self):
        if self.weights is None:
            self.weights = np.asarray([-0.45, 0.30, -0.15, 0.15, -0.10], dtype=float)
        else:
            self.weights = np.asarray(self.weights, dtype=float)

    def predict(self, encoded: EncodedSequence) -> Dict[str, float]:
        phys = encoded.phys  # hydro_n, charge, aromatic, disorder, beta
        features = np.stack(
            [
                phys[:, 0],
                np.abs(phys[:, 1]),
                phys[:, 2],
                phys[:, 3],
                phys[:, 4],
            ],
            axis=1,
        )
        intrinsic = features @ self.weights
        smooth = window_mean(intrinsic, self.window)
        return {
            "intrinsic_profile": smooth,
            "intrinsic_mean": float(np.mean(smooth)),
            "intrinsic_min": float(np.min(smooth)),
            "intrinsic_p10": float(np.percentile(smooth, 10)),
            "intrinsic_score": float(_sigmoid(float(np.mean(smooth)) * 3.0)),
        }


@dataclass
class LocalProcessOps:
    """Local charge screening / hydrophobic nucleation / aromatic stacking."""

    aggregation_percentile: float = 85.0
    hydro_window: int = 7
    charge_window: int = 7
    aromatic_window: int = 5

    def predict(self, encoded: EncodedSequence) -> Dict[str, float]:
        hydro = encoded.phys[:, 0] * 4.5
        charge = encoded.phys[:, 1]
        aromatic = encoded.phys[:, 2]

        local_h = window_mean(hydro, self.hydro_window)
        thr = float(np.percentile(local_h, self.aggregation_percentile)) if len(local_h) else 0.0
        aggregation = float(np.mean(local_h >= thr)) if len(local_h) else 0.0
        screening = float(np.mean(window_mean(np.abs(charge), self.charge_window)))
        stacking = float(np.mean(window_mean(aromatic, self.aromatic_window)))
        solubility_raw = 0.30 * screening - 0.40 * aggregation - 0.30 * stacking
        return {
            "local_screening": screening,
            "local_aggregation": aggregation,
            "local_stacking": stacking,
            "local_solubility_raw": float(solubility_raw),
            "local_solubility_score": float(_sigmoid(solubility_raw * 8.0)),
            "local_hydro_profile": local_h,
        }
