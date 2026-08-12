"""Shared residue encoder for Abscreen."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .constants import (
    AA_TO_IDX,
    AROMATIC,
    BETA,
    DISORDER,
    KD,
    NEGATIVE,
    POSITIVE,
    STANDARD_AA,
)


def clean_sequence(sequence: str) -> str:
    seq = "".join(sequence.split()).upper()
    return "".join(aa if aa in STANDARD_AA else "A" for aa in seq)


def window_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Moving average with edge truncation."""
    n = len(arr)
    if n == 0:
        return arr.astype(float)
    half = window // 2
    csum = np.cumsum(np.insert(arr.astype(float), 0, 0.0))
    out = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = (csum[hi] - csum[lo]) / (hi - lo)
    return out


@dataclass
class EncodedSequence:
    sequence: str
    one_hot: np.ndarray          # (L, 20)
    phys: np.ndarray             # (L, 5) hydro_n, charge, aromatic, disorder, beta
    multi_scale: np.ndarray      # (L, 5*n_windows) window-smoothed phys
    pooled: np.ndarray           # global pooled vector for heads
    residue_features: np.ndarray # (L, F) shared residue vectors


class SharedResidueEncoder:
    """Map each residue to a shared vector used by all prediction heads.

    Channels:
    - AA one-hot (20)
    - Physical priors: hydrophobicity (KD/4.5), charge, aromatic, disorder, beta
    - Multi-scale depthwise window means (default windows 5/7/11)
    """

    def __init__(self, windows: Optional[List[int]] = None):
        self.windows = list(windows or [5, 7, 11])

    def encode(self, sequence: str) -> EncodedSequence:
        seq = clean_sequence(sequence)
        n = len(seq)
        if n == 0:
            raise ValueError("empty sequence")

        one_hot = np.zeros((n, 20), dtype=float)
        for i, aa in enumerate(seq):
            one_hot[i, AA_TO_IDX[aa]] = 1.0

        hydro = np.asarray([KD.get(aa, 0.0) for aa in seq], dtype=float)
        hydro_n = hydro / 4.5
        charge = np.asarray(
            [
                1.0 if aa in POSITIVE else (-1.0 if aa in NEGATIVE else (0.1 if aa == "H" else 0.0))
                for aa in seq
            ],
            dtype=float,
        )
        aromatic = np.asarray([1.0 if aa in AROMATIC else 0.0 for aa in seq], dtype=float)
        disorder = np.asarray([1.0 if aa in DISORDER else 0.0 for aa in seq], dtype=float)
        beta = np.asarray([1.0 if aa in BETA else 0.0 for aa in seq], dtype=float)
        phys = np.stack([hydro_n, charge, aromatic, disorder, beta], axis=1)

        scales = []
        for w in self.windows:
            for c in range(phys.shape[1]):
                scales.append(window_mean(phys[:, c], w))
        multi_scale = np.stack(scales, axis=1) if scales else np.zeros((n, 0), dtype=float)

        residue_features = np.concatenate([one_hot, phys, multi_scale], axis=1)

        # Pooled summary: mean + min + p10 of multi-scale phys at main window (7 or first)
        main_w = 7 if 7 in self.windows else self.windows[0]
        main_idx = self.windows.index(main_w)
        main_block = multi_scale[:, main_idx * 5 : (main_idx + 1) * 5]
        pooled = np.concatenate(
            [
                residue_features.mean(axis=0),
                main_block.mean(axis=0),
                main_block.min(axis=0),
                np.percentile(main_block, 10, axis=0),
                np.asarray([np.log1p(n)], dtype=float),
            ]
        )

        return EncodedSequence(
            sequence=seq,
            one_hot=one_hot,
            phys=phys,
            multi_scale=multi_scale,
            pooled=pooled,
            residue_features=residue_features,
        )

    def encode_phys_profile(self, encoded: EncodedSequence) -> Dict[str, np.ndarray]:
        """Export residue profiles for CSV/report."""
        hydro = encoded.phys[:, 0] * 4.5
        charge = encoded.phys[:, 1]
        aromatic = encoded.phys[:, 2]
        disorder = encoded.phys[:, 3]
        beta = encoded.phys[:, 4]
        main_w = 7 if 7 in self.windows else self.windows[0]
        return {
            "hydrophobicity": hydro,
            "charge": charge,
            "aromaticity": aromatic,
            "disorder_propensity": disorder,
            "beta_propensity": beta,
            "local_hydrophobicity": window_mean(hydro, main_w),
            "local_charge": window_mean(charge, main_w),
            "local_aromaticity": window_mean(aromatic, main_w),
            "local_beta": window_mean(beta, main_w),
        }
