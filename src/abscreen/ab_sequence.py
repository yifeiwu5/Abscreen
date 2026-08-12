"""Structure-free VH / VL developability sequence features for early screening.

Designed for scFv / VHH / Fv sequences without 3D structure. CDR windows are
fractional (Kabat-ish) heuristics — good enough for triage, not numbering.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .constants import (
    ABSEQ_FEATURE_NAMES,
    AROMATIC,
    HYDROPHOBIC,
    KD,
    NEGATIVE,
    POSITIVE,
)
from .encoder import clean_sequence

# re-export for callers
__all__ = ["ABSEQ_FEATURE_NAMES", "ab_sequence_features", "ab_sequence_vector", "split_vh_vl"]

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
except ImportError:  # pragma: no cover
    ProteinAnalysis = None  # type: ignore

# Common scFv linkers (longest first for greedy match)
_LINKERS: Tuple[str, ...] = (
    "GGGGSGGGGSGGGGSGGGGS",
    "GGGGSGGGGSGGGGS",
    "GGGGSGGGGSGGGS",
    "GGGSGGGSGGGS",
    "GSTSGSGKPGSGEGSTKG",
    "EGKSSGSGSESKST",
    "KESGSVSSEQLAQFRSLD",
    "GGGGS" * 5,
)

_NGLYC = re.compile(r"N[^P][ST]")
_DEAMID = re.compile(r"N[GST]")
_ISOASP = re.compile(r"D[GS]")

# IMGT-ish fractional CDR spans on a single Ig domain (~110–130 aa)
_CDR_FRACS: Tuple[Tuple[float, float], ...] = (
    (0.24, 0.35),  # CDR1
    (0.48, 0.58),  # CDR2
    (0.89, 0.98),  # CDR3
)

def split_vh_vl(
    sequence: str,
    heavy: Optional[str] = None,
    light: Optional[str] = None,
) -> Tuple[str, str, int]:
    """Return (vh, vl, linker_len). Prefer explicit heavy/light when provided."""
    if heavy is not None:
        vh = clean_sequence(heavy)
        vl = clean_sequence(light or "")
        full = clean_sequence(sequence) if sequence else (vh + vl)
        linker_len = max(0, len(full) - len(vh) - len(vl)) if full else 0
        if vh and vl and full and vh in full and vl in full:
            i = full.find(vh)
            j = full.find(vl, i + len(vh))
            if j > i:
                linker_len = j - i - len(vh)
        return vh, vl, int(linker_len)

    seq = clean_sequence(sequence)
    for linker in _LINKERS:
        if linker in seq:
            i = seq.index(linker)
            vh, vl = seq[:i], seq[i + len(linker) :]
            if len(vh) >= 70 and len(vl) >= 70:
                return vh, vl, len(linker)
            if len(vh) >= 70 and len(vl) == 0:
                return vh, "", len(linker)

    # VHH / single domain
    if 80 <= len(seq) <= 160:
        return seq, "", 0

    # Heuristic: split near midpoint if two Cys-rich halves look domain-like
    mid = len(seq) // 2
    for delta in range(0, 40, 2):
        for cut in (mid + delta, mid - delta):
            if 90 <= cut <= len(seq) - 90:
                left, right = seq[:cut], seq[cut:]
                if left.count("C") >= 2 and right.count("C") >= 2:
                    return left, right, 0
    return seq, "", 0


def _pi(seq: str) -> float:
    if not seq:
        return 7.0
    if ProteinAnalysis is None:
        # crude charge-balance proxy
        pos = sum(seq.count(a) for a in POSITIVE)
        neg = sum(seq.count(a) for a in NEGATIVE)
        return float(np.clip(7.0 + 0.5 * (pos - neg), 3.0, 11.0))
    try:
        return float(ProteinAnalysis(seq).isoelectric_point())
    except Exception:
        return 7.0


def _net_charge(seq: str) -> float:
    if not seq:
        return 0.0
    return float(sum(1 if a in POSITIVE else (-1 if a in NEGATIVE else 0) for a in seq))


def _mean_hydro(seq: str) -> float:
    if not seq:
        return 0.0
    return float(sum(KD.get(a, 0.0) for a in seq) / len(seq))


def _frac(seq: str, alphabet) -> float:
    if not seq:
        return 0.0
    return float(sum(1 for a in seq if a in alphabet) / len(seq))


def _longest_hydro_run(seq: str) -> float:
    best = cur = 0
    for a in seq:
        if a in HYDROPHOBIC:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return float(best)


def _cdr_mask(n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if n <= 0:
        return mask
    for a, b in _CDR_FRACS:
        lo = int(a * n)
        hi = max(lo + 1, int(b * n))
        mask[lo : min(n, hi)] = True
    return mask


def _chain_features(seq: str, prefix: str) -> Dict[str, float]:
    n = len(seq)
    if n == 0:
        keys = [
            f"{prefix}_net_charge",
            f"{prefix}_charge_density",
            f"{prefix}_mean_hydro",
            f"{prefix}_pi",
            f"{prefix}_aromatic_frac",
            f"{prefix}_hydrophobic_frac",
            f"{prefix}_cdr_len",
            f"{prefix}_cdr_hydro",
            f"{prefix}_cdr_aromatic",
            f"{prefix}_cdr_charge",
            f"{prefix}_cdr3_len",
            f"{prefix}_hydro_run",
            f"{prefix}_cys",
            f"{prefix}_unpaired_cys",
            f"{prefix}_nglyc",
            f"{prefix}_deamid",
            f"{prefix}_isoasp",
            f"{prefix}_met",
            f"{prefix}_trp",
        ]
        return {k: 0.0 for k in keys}

    charge = _net_charge(seq)
    mask = _cdr_mask(n)
    cdr = "".join(a for a, m in zip(seq, mask) if m)
    # CDR3 ≈ last fractional window
    a3, b3 = _CDR_FRACS[-1]
    cdr3 = seq[int(a3 * n) : max(int(a3 * n) + 1, int(b3 * n))]
    cys = seq.count("C")
    out = {
        f"{prefix}_net_charge": charge,
        f"{prefix}_charge_density": charge / n,
        f"{prefix}_mean_hydro": _mean_hydro(seq),
        f"{prefix}_pi": _pi(seq),
        f"{prefix}_aromatic_frac": _frac(seq, AROMATIC),
        f"{prefix}_hydrophobic_frac": _frac(seq, HYDROPHOBIC),
        f"{prefix}_cdr_len": float(len(cdr)),
        f"{prefix}_cdr_hydro": _mean_hydro(cdr),
        f"{prefix}_cdr_aromatic": _frac(cdr, AROMATIC),
        f"{prefix}_cdr_charge": _net_charge(cdr) / max(len(cdr), 1),
        f"{prefix}_cdr3_len": float(len(cdr3)),
        f"{prefix}_hydro_run": _longest_hydro_run(seq),
        f"{prefix}_cys": float(cys),
        f"{prefix}_unpaired_cys": float(cys % 2),
        f"{prefix}_nglyc": float(len(_NGLYC.findall(seq))),
        f"{prefix}_deamid": float(len(_DEAMID.findall(seq))),
        f"{prefix}_isoasp": float(len(_ISOASP.findall(seq))),
        f"{prefix}_met": float(seq.count("M")),
        f"{prefix}_trp": float(seq.count("W")),
    }
    return out


def _light_chain_type(vl: str) -> Tuple[float, float]:
    """Very rough kappa / lambda C-terminal motif hints."""
    if not vl:
        return 0.0, 0.0
    tail = vl[-20:]
    kappa = 1.0 if ("FGQGTK" in vl or "FGQGT" in tail or "VEIK" in tail) else 0.0
    lam = 1.0 if ("FGGGTK" in vl or "FGGGT" in tail or "VL" == vl[-2:]) else 0.0
    if kappa == 0.0 and lam == 0.0:
        # soft fallback: kappa often ends with K, lambda with L
        if vl.endswith("K"):
            kappa = 0.5
        elif vl.endswith("L"):
            lam = 0.5
    return kappa, lam


def ab_sequence_features(
    sequence: str,
    heavy: Optional[str] = None,
    light: Optional[str] = None,
) -> Dict[str, float]:
    """Compute fixed-length VH/VL developability features (no structure)."""
    vh, vl, linker_len = split_vh_vl(sequence, heavy=heavy, light=light)
    vh_f = _chain_features(vh, "abseq_vh")
    vl_f = _chain_features(vl, "abseq_vl")
    kappa, lam = _light_chain_type(vl)
    paired = 1.0 if (vh and vl) else 0.0
    vhh = 1.0 if (vh and not vl and 80 <= len(vh) <= 160) else 0.0

    fv_charge = vh_f["abseq_vh_net_charge"] + vl_f["abseq_vl_net_charge"]
    fv_n = max(len(vh) + len(vl), 1)
    fv_hydro = (
        (vh_f["abseq_vh_mean_hydro"] * len(vh) + vl_f["abseq_vl_mean_hydro"] * len(vl)) / fv_n
        if fv_n
        else 0.0
    )
    fv_aro = (
        (vh_f["abseq_vh_aromatic_frac"] * len(vh) + vl_f["abseq_vl_aromatic_frac"] * len(vl)) / fv_n
        if fv_n
        else 0.0
    )

    liability = (
        vh_f["abseq_vh_nglyc"]
        + vl_f["abseq_vl_nglyc"]
        + vh_f["abseq_vh_deamid"]
        + vl_f["abseq_vl_deamid"]
        + vh_f["abseq_vh_isoasp"]
        + vl_f["abseq_vl_isoasp"]
        + vh_f["abseq_vh_unpaired_cys"]
        + vl_f["abseq_vl_unpaired_cys"]
    )
    cdr_liab = (
        vh_f["abseq_vh_nglyc"]
        + vl_f["abseq_vl_nglyc"]
        + 0.5 * (vh_f["abseq_vh_met"] + vl_f["abseq_vl_met"])
        + 0.5 * (vh_f["abseq_vh_trp"] + vl_f["abseq_vl_trp"])
    )

    out: Dict[str, float] = {
        "abseq_is_paired": paired,
        "abseq_is_vhh": vhh,
        "abseq_linker_len": float(linker_len),
        "abseq_vh_len": float(len(vh)),
        "abseq_vl_len": float(len(vl)),
        "abseq_len_ratio": float(len(vh) / max(len(vl), 1)) if paired else float(len(vh)),
        "abseq_fv_net_charge": fv_charge,
        "abseq_charge_asym": vh_f["abseq_vh_net_charge"] - vl_f["abseq_vl_net_charge"],
        "abseq_hydro_asym": vh_f["abseq_vh_mean_hydro"] - vl_f["abseq_vl_mean_hydro"],
        "abseq_pi_delta": vh_f["abseq_vh_pi"] - vl_f["abseq_vl_pi"],
        "abseq_aromatic_asym": vh_f["abseq_vh_aromatic_frac"] - vl_f["abseq_vl_aromatic_frac"],
        "abseq_fv_mean_hydro": float(fv_hydro),
        "abseq_fv_aromatic_frac": float(fv_aro),
        "abseq_fv_charge_density": fv_charge / fv_n,
        **vh_f,
        **vl_f,
        "abseq_vl_kappa_like": kappa,
        "abseq_vl_lambda_like": lam,
        "abseq_liability_total": float(liability),
        "abseq_cdr_liability": float(cdr_liab),
    }
    # ensure stable key set / order
    return {k: float(out.get(k, 0.0)) for k in ABSEQ_FEATURE_NAMES}


def ab_sequence_vector(
    sequence: str,
    heavy: Optional[str] = None,
    light: Optional[str] = None,
) -> np.ndarray:
    d = ab_sequence_features(sequence, heavy=heavy, light=light)
    return np.asarray([d[k] for k in ABSEQ_FEATURE_NAMES], dtype=float)
