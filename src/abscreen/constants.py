"""Shared constants for Abscreen."""
from __future__ import annotations

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(STANDARD_AA)}

AROMATIC = frozenset("FWY")
POSITIVE = frozenset("KR")
NEGATIVE = frozenset("DE")
DISORDER = frozenset("PESQKAG")
BETA = frozenset("VIYFW TCM".replace(" ", ""))
HYDROPHOBIC = frozenset("AVILMFWY")

# Kyte-Doolittle hydrophobicity (fallback if Bio unavailable)
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

COMPOSITION_FEATURE_NAMES = [
    "K-R", "D-E", "naa", "totperc",
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
    "K+R", "D+E", "K+R-D-E", "K+R+D+E", "F+W+Y", "pI", "KyteDoo", "abs-charge",
    "FoldIndex", "disorder", "entropy", "betapropensity",
]

HEAD_FEATURE_NAMES = [
    "composition_logit",
    "intrinsic_mean",
    "intrinsic_min",
    "intrinsic_p10",
    "local_screening",
    "local_aggregation",
    "local_stacking",
    "local_solubility_raw",
    "mean_hydro",
    "mean_abs_charge",
    "mean_aromatic",
    "mean_disorder",
    "mean_beta",
    "log_length",
    "ab_enabled",
    "ab_cdr_agg",
    "ab_charge_patch",
    "ab_hydro_patch",
    "ab_unpaired_cys",
    "ab_nglyc",
]

ABSEQ_FEATURE_NAMES = [
    "abseq_is_paired",
    "abseq_is_vhh",
    "abseq_linker_len",
    "abseq_vh_len",
    "abseq_vl_len",
    "abseq_len_ratio",
    "abseq_fv_net_charge",
    "abseq_charge_asym",
    "abseq_hydro_asym",
    "abseq_pi_delta",
    "abseq_aromatic_asym",
    "abseq_fv_mean_hydro",
    "abseq_fv_aromatic_frac",
    "abseq_fv_charge_density",
    "abseq_vh_net_charge",
    "abseq_vh_charge_density",
    "abseq_vh_mean_hydro",
    "abseq_vh_pi",
    "abseq_vh_aromatic_frac",
    "abseq_vh_hydrophobic_frac",
    "abseq_vh_cdr_len",
    "abseq_vh_cdr_hydro",
    "abseq_vh_cdr_aromatic",
    "abseq_vh_cdr_charge",
    "abseq_vh_cdr3_len",
    "abseq_vh_hydro_run",
    "abseq_vh_cys",
    "abseq_vh_unpaired_cys",
    "abseq_vh_nglyc",
    "abseq_vh_deamid",
    "abseq_vh_isoasp",
    "abseq_vh_met",
    "abseq_vh_trp",
    "abseq_vl_net_charge",
    "abseq_vl_charge_density",
    "abseq_vl_mean_hydro",
    "abseq_vl_pi",
    "abseq_vl_aromatic_frac",
    "abseq_vl_hydrophobic_frac",
    "abseq_vl_cdr_len",
    "abseq_vl_cdr_hydro",
    "abseq_vl_cdr_aromatic",
    "abseq_vl_cdr_charge",
    "abseq_vl_cdr3_len",
    "abseq_vl_hydro_run",
    "abseq_vl_cys",
    "abseq_vl_unpaired_cys",
    "abseq_vl_nglyc",
    "abseq_vl_deamid",
    "abseq_vl_isoasp",
    "abseq_vl_met",
    "abseq_vl_trp",
    "abseq_vl_kappa_like",
    "abseq_vl_lambda_like",
    "abseq_liability_total",
    "abseq_cdr_liability",
]

CHANNEL_FEATURE_NAMES = (
    [f"comp::{n}" for n in COMPOSITION_FEATURE_NAMES]
    + list(HEAD_FEATURE_NAMES)
    + list(ABSEQ_FEATURE_NAMES)
)
