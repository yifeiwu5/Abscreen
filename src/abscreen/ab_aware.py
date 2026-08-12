"""Antibody-aware local patch operators."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .constants import AROMATIC, HYDROPHOBIC, NEGATIVE, POSITIVE
from .encoder import EncodedSequence, clean_sequence, window_mean

# N-glycosylation sequon N-X-[ST] (X != P)
_NGLYC = re.compile(r"N[^P][ST]")


def _detect_antibody(seq: str) -> bool:
    """Heuristic antibody / nanobody detection from length + hallmark motifs."""
    n = len(seq)
    # typical VH/VL or scFv / nanobody length bands
    if not (90 <= n <= 280 or 400 <= n <= 900):
        # still allow short nanobodies / long IgGs loosely
        if not (80 <= n <= 1500):
            return False
    # hallmark: conserved Cys spacing + FR-ish motifs
    cys = [i for i, aa in enumerate(seq) if aa == "C"]
    if len(cys) < 2:
        return False
    has_wx = "W" in seq[max(0, cys[0]) : min(n, cys[0] + 20)] if cys else False
    has_motif = ("QVQL" in seq) or ("EVQL" in seq) or ("DIQM" in seq) or ("DIQL" in seq) or ("QSALT" in seq) or ("VTVS" in seq)
    # length band for Ab-like domains
    domain_like = (100 <= n <= 140) or (210 <= n <= 260) or (420 <= n <= 500)
    return bool((has_motif or has_wx) and (domain_like or n >= 100))


def _cdr_like_regions(n: int) -> List[Tuple[int, int]]:
    """Rough CDR-like windows on a single Ig domain (Kabat-ish fractions)."""
    # For length ~110-130 domain; scale by n
    fracs = [(0.22, 0.35), (0.45, 0.58), (0.78, 0.95)]
    out = []
    for a, b in fracs:
        lo = int(a * n)
        hi = max(lo + 1, int(b * n))
        out.append((lo, min(n, hi)))
    return out


@dataclass
class AbAwarePatches:
    """Antibody-aware aggregation / charge / glycosylation patch scores."""

    force_enable: Optional[bool] = None

    def predict(self, encoded: EncodedSequence) -> Dict[str, float]:
        seq = encoded.sequence
        enabled = self.force_enable if self.force_enable is not None else _detect_antibody(seq)
        if not enabled:
            return {
                "ab_enabled": 0.0,
                "ab_cdr_agg": 0.0,
                "ab_charge_patch": 0.0,
                "ab_hydro_patch": 0.0,
                "ab_unpaired_cys": 0.0,
                "ab_nglyc": 0.0,
                "ab_risk_flags": [],
            }

        hydro = encoded.phys[:, 0] * 4.5
        charge = encoded.phys[:, 1]
        local_h = window_mean(hydro, 7)
        local_c = window_mean(charge, 7)

        regions = _cdr_like_regions(len(seq))
        cdr_mask = np.zeros(len(seq), dtype=bool)
        for lo, hi in regions:
            cdr_mask[lo:hi] = True

        # CDR neighborhood aggregation: hydrophobic + aromatic enrichment
        aromatic = encoded.phys[:, 2]
        cdr_agg = float(np.mean(local_h[cdr_mask])) if cdr_mask.any() else 0.0
        cdr_aro = float(np.mean(aromatic[cdr_mask])) if cdr_mask.any() else 0.0
        ab_cdr_agg = float(0.7 * (cdr_agg / 4.5) + 0.3 * cdr_aro)

        # Surface charge / hydro patch proxies (sequence-level)
        thr_h = float(np.percentile(local_h, 90)) if len(local_h) else 0.0
        thr_c_pos = float(np.percentile(local_c, 90)) if len(local_c) else 0.0
        thr_c_neg = float(np.percentile(local_c, 10)) if len(local_c) else 0.0
        ab_hydro_patch = float(np.mean(local_h >= thr_h))
        ab_charge_patch = float(np.mean((local_c >= thr_c_pos) | (local_c <= thr_c_neg)))

        # unpaired Cys: odd count => risk
        n_cys = seq.count("C")
        ab_unpaired_cys = 1.0 if (n_cys % 2 == 1) else (0.3 if n_cys >= 6 else 0.0)

        # N-glycosylation sequons
        ab_nglyc = float(len(_NGLYC.findall(seq)))

        flags: List[str] = ["antibody_like"]
        if ab_cdr_agg > 0.35:
            flags.append("ab_cdr_hydrophobic")
        if ab_hydro_patch > 0.12:
            flags.append("ab_hydrophobic_patch")
        if ab_charge_patch > 0.18:
            flags.append("ab_charge_patch")
        if ab_unpaired_cys >= 1.0:
            flags.append("ab_unpaired_cys")
        if ab_nglyc >= 1.0:
            flags.append("ab_nglycosylation_motif")

        return {
            "ab_enabled": 1.0,
            "ab_cdr_agg": ab_cdr_agg,
            "ab_charge_patch": ab_charge_patch,
            "ab_hydro_patch": ab_hydro_patch,
            "ab_unpaired_cys": ab_unpaired_cys,
            "ab_nglyc": ab_nglyc,
            "ab_risk_flags": flags,
        }
