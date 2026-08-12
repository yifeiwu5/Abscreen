"""Abscreen end-to-end model: SharedEncoder → heads → CoupledFusion / TabularFusion."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from .ab_aware import AbAwarePatches
from .ab_sequence import ab_sequence_features
from .composition import CompositionCalibrator, composition_feature_vector
from .constants import COMPOSITION_FEATURE_NAMES
from .encoder import SharedResidueEncoder, clean_sequence
from .fusion import CoupledFusion
from .heads import IntrinsicProfileNet, LocalProcessOps
from .tabular_fusion import TabularFusion

PathLike = Union[str, Path]


def default_artifacts_dir() -> Path:
    # src/abscreen -> src -> Abscreen -> artifacts
    return Path(__file__).resolve().parents[2] / "artifacts"


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -60, 60))
    return 1.0 / (1.0 + math.exp(-x))


class AbscreenModel:
    """Coupled solubility / aggregation model."""

    def __init__(
        self,
        composition: Optional[CompositionCalibrator] = None,
        fusion: Optional[Union[CoupledFusion, TabularFusion]] = None,
        encoder: Optional[SharedResidueEncoder] = None,
        intrinsic: Optional[IntrinsicProfileNet] = None,
        local: Optional[LocalProcessOps] = None,
        ab: Optional[AbAwarePatches] = None,
        enable_ab: bool = True,
        use_ab_in_fusion: bool = True,
    ):
        self.encoder = encoder or SharedResidueEncoder()
        self.composition = composition or CompositionCalibrator()
        self.intrinsic = intrinsic or IntrinsicProfileNet()
        self.local = local or LocalProcessOps()
        self.ab = ab or AbAwarePatches()
        self.fusion = fusion or CoupledFusion()
        self.enable_ab = enable_ab
        self.use_ab_in_fusion = use_ab_in_fusion

    @classmethod
    def from_artifacts(cls, artifacts_dir: Optional[PathLike] = None, enable_ab: bool = True) -> "AbscreenModel":
        root = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
        comp_path = root / "composition_calibrator.json"
        fuse_path = root / "coupled_fusion.json"
        tab_path = root / "tabular_fusion.json"
        meta_path = root / "model_meta.json"
        if not comp_path.exists():
            raise FileNotFoundError(
                f"Abscreen artifacts not found under {root}. "
                "Run: python benchmark/train.py"
            )
        if not fuse_path.exists() and not tab_path.exists():
            raise FileNotFoundError(
                f"Abscreen fusion artifacts not found under {root}. "
                "Run: python benchmark/train.py"
            )
        composition = CompositionCalibrator.load(comp_path)
        fusion: Union[CoupledFusion, TabularFusion]
        if tab_path.exists():
            fusion = TabularFusion.load(root)
        else:
            fusion = CoupledFusion.load(fuse_path)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        use_ab = bool(meta.get("use_ab_in_fusion", True)) and enable_ab
        return cls(composition=composition, fusion=fusion, enable_ab=enable_ab, use_ab_in_fusion=use_ab)

    def channel_features(
        self,
        sequence: str,
        force_ab: Optional[bool] = None,
        heavy: Optional[str] = None,
        light: Optional[str] = None,
    ) -> Dict[str, object]:
        seq = clean_sequence(sequence)
        encoded = self.encoder.encode(seq)
        comp_vec = composition_feature_vector(seq)
        comp = self.composition.score_sequence(seq)
        intr = self.intrinsic.predict(encoded)
        loc = self.local.predict(encoded)

        ab_head = self.ab
        if force_ab is not None:
            ab_head = AbAwarePatches(force_enable=force_ab)
        elif not self.enable_ab:
            ab_head = AbAwarePatches(force_enable=False)
        ab = ab_head.predict(encoded)
        abseq = ab_sequence_features(seq, heavy=heavy, light=light)

        phys = encoded.phys
        head = {
            "composition_logit": float(comp["composition_logit"]),
            "intrinsic_mean": float(intr["intrinsic_mean"]),
            "intrinsic_min": float(intr["intrinsic_min"]),
            "intrinsic_p10": float(intr["intrinsic_p10"]),
            "local_screening": float(loc["local_screening"]),
            "local_aggregation": float(loc["local_aggregation"]),
            "local_stacking": float(loc["local_stacking"]),
            "local_solubility_raw": float(loc["local_solubility_raw"]),
            "mean_hydro": float(np.mean(phys[:, 0])),
            "mean_abs_charge": float(np.mean(np.abs(phys[:, 1]))),
            "mean_aromatic": float(np.mean(phys[:, 2])),
            "mean_disorder": float(np.mean(phys[:, 3])),
            "mean_beta": float(np.mean(phys[:, 4])),
            "log_length": float(np.log1p(len(seq))),
            "ab_enabled": float(ab["ab_enabled"]),
            "ab_cdr_agg": float(ab["ab_cdr_agg"]),
            "ab_charge_patch": float(ab["ab_charge_patch"]),
            "ab_hydro_patch": float(ab["ab_hydro_patch"]),
            "ab_unpaired_cys": float(ab["ab_unpaired_cys"]),
            "ab_nglyc": float(ab["ab_nglyc"]),
        }
        feats = {f"comp::{n}": float(comp_vec[i]) for i, n in enumerate(COMPOSITION_FEATURE_NAMES)}
        feats.update(head)
        feats.update(abseq)
        return {
            "sequence": seq,
            "encoded": encoded,
            "composition": comp,
            "composition_vector": comp_vec,
            "intrinsic": intr,
            "local": loc,
            "ab": ab,
            "abseq": abseq,
            "channel": feats,
        }

    def _channel_vector(self, channel: Dict[str, float], names: Optional[List[str]] = None) -> np.ndarray:
        names = names or list(self.fusion.feature_names)
        channel = dict(channel)
        if not self.use_ab_in_fusion:
            for k in list(channel):
                if k.startswith("ab_") or k.startswith("abseq_") or k == "ab_enabled":
                    channel[k] = 0.0
        return np.asarray([float(channel.get(n, 0.0)) for n in names], dtype=float)

    def predict(
        self,
        sequence: str,
        sequence_id: str = "query",
        force_ab: Optional[bool] = None,
        heavy: Optional[str] = None,
        light: Optional[str] = None,
    ) -> Dict[str, object]:
        packed = self.channel_features(sequence, force_ab=force_ab, heavy=heavy, light=light)
        vec = self._channel_vector(packed["channel"])  # type: ignore
        score = float(self.fusion.predict_proba(vec)[0])
        loc = packed["local"]
        ab = packed["ab"]
        abseq = packed["abseq"]  # type: ignore
        aggregation_risk = float(1.0 - float(loc["local_solubility_score"]))
        ab_like = (
            float(ab["ab_enabled"]) > 0
            or float(abseq.get("abseq_is_paired", 0)) > 0
            or float(abseq.get("abseq_is_vhh", 0)) > 0
        )
        if ab_like:
            aggregation_risk = float(
                np.clip(
                    0.55 * aggregation_risk
                    + 0.15 * float(ab["ab_cdr_agg"])
                    + 0.10 * float(ab["ab_hydro_patch"])
                    + 0.05 * float(ab["ab_charge_patch"])
                    + 0.10 * float(np.clip(abseq.get("abseq_fv_mean_hydro", 0.0) / 2.0, 0.0, 1.0))
                    + 0.05 * float(np.clip(abseq.get("abseq_cdr_liability", 0.0) / 5.0, 0.0, 1.0)),
                    0.0,
                    1.0,
                )
            )

        out: Dict[str, object] = {
            "sequence_id": sequence_id,
            "solubility_score": score,
            "abscreen_score": score,
            "aggregation_risk": aggregation_risk,
            "composition_score": float(packed["composition"]["composition_score"]),
            "composition_logit": float(packed["composition"]["composition_logit"]),
            "composition_source": "abscreen",
            "intrinsic_score": float(packed["intrinsic"]["intrinsic_score"]),
            "intrinsic_mean": float(packed["intrinsic"]["intrinsic_mean"]),
            "intrinsic_min": float(packed["intrinsic"]["intrinsic_min"]),
            "intrinsic_p10": float(packed["intrinsic"]["intrinsic_p10"]),
            "local_screening": float(loc["local_screening"]),
            "local_aggregation": float(loc["local_aggregation"]),
            "local_stacking": float(loc["local_stacking"]),
            "local_solubility_score": float(loc["local_solubility_score"]),
            "ab_enabled": float(ab["ab_enabled"]),
            "ab_cdr_agg": float(ab["ab_cdr_agg"]),
            "ab_charge_patch": float(ab["ab_charge_patch"]),
            "ab_hydro_patch": float(ab["ab_hydro_patch"]),
            "ab_unpaired_cys": float(ab["ab_unpaired_cys"]),
            "ab_nglyc": float(ab["ab_nglyc"]),
            "ab_risk_flags": list(ab["ab_risk_flags"]),
            "abseq_vh_len": float(abseq.get("abseq_vh_len", 0.0)),
            "abseq_vl_len": float(abseq.get("abseq_vl_len", 0.0)),
            "abseq_charge_asym": float(abseq.get("abseq_charge_asym", 0.0)),
            "abseq_liability_total": float(abseq.get("abseq_liability_total", 0.0)),
            "_packed": packed,
        }
        return out

    def predict_batch(self, records: List[tuple]) -> List[Dict[str, object]]:
        """records: list of (sequence_id, sequence)."""
        return [self.predict(seq, sequence_id=sid) for sid, seq in records]
