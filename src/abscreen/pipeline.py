"""Abscreen scoring pipeline."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from .model import AbscreenModel, default_artifacts_dir
from .modes import mode_settings, parse_mode
from .report import write_report
from .scoring import build_risk_flags, estimate_confidence
from .types import ResidueProfile, ScoreResult, SequenceRecord


def _read_fasta(path: str) -> List[SequenceRecord]:
    records: List[SequenceRecord] = []
    current_id = None
    current_desc = ""
    chunks: List[str] = []

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    records.append(SequenceRecord(current_id, "".join(chunks), current_desc))
                header = line[1:].strip()
                parts = header.split(maxsplit=1)
                current_id = parts[0]
                current_desc = parts[1] if len(parts) > 1 else ""
                chunks = []
            else:
                chunks.append(line)

    if current_id is not None:
        records.append(SequenceRecord(current_id, "".join(chunks), current_desc))
    return records


def _extend_risk_flags(base: List[str], pred: Dict) -> List[str]:
    flags = list(base)
    for f in pred.get("ab_risk_flags") or []:
        if f not in flags:
            flags.append(str(f))
    return flags


class AbscreenPipeline:
    def __init__(
        self,
        config: Dict,
        model: Optional[AbscreenModel] = None,
        mode: str = "esol",
    ):
        self.config = config or {}
        self.mode = parse_mode(mode)
        art_dir, enable_ab, force_ab = mode_settings(self.mode)
        self.force_ab = force_ab
        model_cfg = dict(self.config.get("model", {}) or {})
        # Optional explicit override still allowed via config
        artifacts = model_cfg.get("artifacts_dir")
        if artifacts is not None and str(artifacts).strip().lower() not in {"", "null", "none"}:
            art_dir = Path(artifacts)
            if not art_dir.is_absolute():
                art_dir = default_artifacts_dir().parent / art_dir
        if model is not None:
            self.model = model
        else:
            self.model = AbscreenModel.from_artifacts(art_dir, enable_ab=enable_ab)

    @classmethod
    def from_yaml(cls, path: str, mode: str = "esol") -> "AbscreenPipeline":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(yaml.safe_load(handle), mode=mode)

    def score_record(self, record: SequenceRecord) -> ScoreResult:
        return self.score_records([record])[0]

    def score_records(self, records: List[SequenceRecord]) -> List[ScoreResult]:
        seq_cfg = self.config.get("sequence", {}) or {}
        min_len = int(seq_cfg.get("min_length", 1))
        max_len = int(seq_cfg.get("max_length", 10_000_000))
        conf_cfg = self.config.get("confidence", {}) or {}
        pH = float((self.config.get("physics", {}) or {}).get("pH", 7.4))
        force_ab = bool(self.force_ab)

        results: List[ScoreResult] = []
        for record in records:
            sequence = "".join(record.sequence.split()).upper()
            if not (min_len <= len(sequence) <= max_len):
                raise ValueError(
                    f"sequence {record.sequence_id} length {len(sequence)} out of bounds [{min_len}, {max_len}]"
                )
            pred = self.model.predict(
                sequence, sequence_id=record.sequence_id, force_ab=force_ab
            )
            packed = pred.pop("_packed")
            encoded = packed["encoded"]
            seq_clean = encoded.sequence

            analysis = ProteinAnalysis(seq_clean)
            gravy = float(analysis.gravy(scale="KyteDoolitle"))
            charge_at_ph = float(analysis.charge_at_pH(pH))
            pi = float(analysis.isoelectric_point())

            profiles_dict = self.model.encoder.encode_phys_profile(encoded)
            intr_prof = packed["intrinsic"]["intrinsic_profile"]
            profile: List[ResidueProfile] = []
            for i, aa in enumerate(sequence):
                j = min(i, len(seq_clean) - 1)
                hydro = float(profiles_dict["hydrophobicity"][j])
                charge = float(profiles_dict["charge"][j])
                aromatic = float(profiles_dict["aromaticity"][j])
                beta = float(profiles_dict["beta_propensity"][j])
                disorder = float(profiles_dict["disorder_propensity"][j])
                local_h = float(profiles_dict["local_hydrophobicity"][j])
                local_c = float(profiles_dict["local_charge"][j])
                local_a = float(profiles_dict["local_aromaticity"][j])
                local_b = float(profiles_dict["local_beta"][j])
                intr_i = float(intr_prof[j])
                profile.append(
                    ResidueProfile(
                        position=i + 1,
                        residue=aa,
                        hydrophobicity=hydro,
                        charge=charge,
                        aromaticity=aromatic,
                        beta_propensity=beta,
                        disorder_propensity=disorder,
                        local_hydrophobicity=local_h,
                        local_charge=local_c,
                        local_aromaticity=local_a,
                        local_beta=local_b,
                        intrinsic_score=intr_i,
                        pattern_score=0.0,
                        gatekeeping_score=0.0,
                        risk_score=float(-intr_i + 0.25 * aromatic),
                    )
                )

            length = len(sequence)
            STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
            noncanonical = 1.0 - sum(1 for aa in sequence if aa in STANDARD) / max(length, 1)
            local_hydro = profiles_dict["local_hydrophobicity"]
            hotspot_cut = float(np.percentile(local_hydro, 85)) if length else 0.0

            features = {
                "length": float(length),
                "gravy": gravy,
                "charge_at_ph": charge_at_ph,
                "isoelectric_point": pi,
                "noncanonical_fraction": float(noncanonical),
                "hydrophobic_fraction": float(np.mean([1.0 if aa in "AVILMFWY" else 0.0 for aa in seq_clean])),
                "positive_fraction": float(np.mean([1.0 if aa in "KRH" else 0.0 for aa in seq_clean])),
                "negative_fraction": float(np.mean([1.0 if aa in "DE" else 0.0 for aa in seq_clean])),
                "aromatic_fraction": float(np.mean(profiles_dict["aromaticity"])),
                "beta_fraction": float(np.mean(profiles_dict["beta_propensity"])),
                "disorder_fraction": float(np.mean(profiles_dict["disorder_propensity"])),
                "abs_charge_density": float(np.mean(np.abs(profiles_dict["charge"]))),
                "charge_asymmetry": abs(
                    float(np.mean([1.0 if aa in "KRH" else 0.0 for aa in seq_clean]))
                    - float(np.mean([1.0 if aa in "DE" else 0.0 for aa in seq_clean]))
                ),
                "composition_score": float(pred["composition_score"]),
                "composition_source": "abscreen",
                "composition_logit": float(pred["composition_logit"]),
                "intrinsic_profile_score": float(pred["intrinsic_score"]),
                "local_solubility_score": float(pred["local_solubility_score"]),
                "local_screening": float(pred["local_screening"]),
                "local_stacking": float(pred["local_stacking"]),
                "local_aggregation": float(pred["local_aggregation"]),
                "ab_enabled": float(pred["ab_enabled"]),
                "ab_cdr_agg": float(pred["ab_cdr_agg"]),
                "ab_hydro_patch": float(pred["ab_hydro_patch"]),
                "ab_charge_patch": float(pred["ab_charge_patch"]),
                "abseq_vh_len": float(pred.get("abseq_vh_len", 0.0)),
                "abseq_vl_len": float(pred.get("abseq_vl_len", 0.0)),
                "abseq_charge_asym": float(pred.get("abseq_charge_asym", 0.0)),
                "abseq_liability_total": float(pred.get("abseq_liability_total", 0.0)),
                "low_complexity_fraction": 0.0,
                "hotspot_count": float(np.sum(local_hydro >= hotspot_cut) > 0),
                "local_hydro_max": float(np.max(local_hydro)) if length else 0.0,
                "local_hydro_mean": float(np.mean(local_hydro)) if length else 0.0,
                "aggregation_risk_raw": float(pred["aggregation_risk"]),
                "solubility_raw": float(pred["solubility_score"]),
            }

            confidence = estimate_confidence(features, conf_cfg)
            risk_flags = _extend_risk_flags(build_risk_flags(features), pred)

            results.append(
                ScoreResult(
                    sequence_id=record.sequence_id,
                    length=length,
                    sequence=sequence,
                    hydrophobicity_score=gravy,
                    charge_score=charge_at_ph,
                    isoelectric_point=pi,
                    aggregation_risk_score=float(pred["aggregation_risk"]),
                    solubility_score=float(pred["solubility_score"]),
                    abscreen_score=float(pred["abscreen_score"]),
                    confidence_score=float(confidence),
                    risk_flags=risk_flags,
                    features=features,
                    reference={},
                    profile=profile,
                )
            )
        return results

    def score_fasta(self, fasta_path: str) -> List[ScoreResult]:
        return self.score_records(_read_fasta(fasta_path))

    def export(self, rows: List[ScoreResult], outdir: str) -> Dict[str, str]:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        profiles_dir = out / "profiles"
        profiles_dir.mkdir(parents=True, exist_ok=True)

        csv_path = out / "results.csv"
        json_path = out / "results.json"

        feature_keys = sorted({k for row in rows for k in row.features.keys()})
        reference_keys = sorted({k for row in rows for k in row.reference.keys()})
        fieldnames = [
            "sequence_id",
            "length",
            "hydrophobicity_score",
            "charge_score",
            "isoelectric_point",
            "aggregation_risk_score",
            "solubility_score",
            "abscreen_score",
            "confidence_score",
            "risk_flags",
            "sequence",
        ] + feature_keys + [f"ref_{k}_percentile" for k in reference_keys] + [f"ref_{k}_centered" for k in reference_keys]

        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                item = {
                    "sequence_id": row.sequence_id,
                    "length": row.length,
                    "hydrophobicity_score": row.hydrophobicity_score,
                    "charge_score": row.charge_score,
                    "isoelectric_point": row.isoelectric_point,
                    "aggregation_risk_score": row.aggregation_risk_score,
                    "solubility_score": row.solubility_score,
                    "abscreen_score": row.abscreen_score,
                    "confidence_score": row.confidence_score,
                    "risk_flags": ";".join(row.risk_flags),
                    "sequence": row.sequence,
                }
                for key in feature_keys:
                    value = row.features.get(key, "")
                    if isinstance(value, dict):
                        value = json.dumps(value, ensure_ascii=False)
                    item[key] = value
                for key in reference_keys:
                    ref = row.reference.get(key, {})
                    item[f"ref_{key}_percentile"] = ref.get("reference_percentile", "")
                    item[f"ref_{key}_centered"] = ref.get("reference_centered", "")
                writer.writerow(item)

        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump([row.as_dict() for row in rows], handle, indent=2, ensure_ascii=False)

        if bool((self.config.get("output", {}) or {}).get("write_profiles", True)):
            for row in rows:
                profile_path = profiles_dir / f"{row.sequence_id}.csv"
                with open(profile_path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=[
                            "position",
                            "residue",
                            "hydrophobicity",
                            "charge",
                            "aromaticity",
                            "beta_propensity",
                            "disorder_propensity",
                            "local_hydrophobicity",
                            "local_charge",
                            "local_aromaticity",
                            "local_beta",
                            "intrinsic_score",
                            "pattern_score",
                            "gatekeeping_score",
                            "risk_score",
                        ],
                    )
                    writer.writeheader()
                    for rf in row.profile:
                        writer.writerow(
                            {
                                "position": rf.position,
                                "residue": rf.residue,
                                "hydrophobicity": rf.hydrophobicity,
                                "charge": rf.charge,
                                "aromaticity": rf.aromaticity,
                                "beta_propensity": rf.beta_propensity,
                                "disorder_propensity": rf.disorder_propensity,
                                "local_hydrophobicity": rf.local_hydrophobicity,
                                "local_charge": rf.local_charge,
                                "local_aromaticity": rf.local_aromaticity,
                                "local_beta": rf.local_beta,
                                "intrinsic_score": rf.intrinsic_score,
                                "pattern_score": rf.pattern_score,
                                "gatekeeping_score": rf.gatekeeping_score,
                                "risk_score": rf.risk_score,
                            }
                        )

        if bool((self.config.get("output", {}) or {}).get("write_feature_table", True)):
            feature_path = out / "feature_table.csv"
            feature_keys = sorted({k for row in rows for k in row.features.keys()})
            with open(feature_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sequence_id"] + feature_keys)
                writer.writeheader()
                for row in rows:
                    item = {"sequence_id": row.sequence_id}
                    for key in feature_keys:
                        value = row.features.get(key, "")
                        if isinstance(value, dict):
                            value = json.dumps(value, ensure_ascii=False)
                        item[key] = value
                    writer.writerow(item)
        else:
            feature_path = None

        outputs = {
            "csv": str(csv_path),
            "json": str(json_path),
            "profiles_dir": str(profiles_dir),
        }
        if feature_path is not None:
            outputs["feature_table"] = str(feature_path)
        if bool((self.config.get("output", {}) or {}).get("write_report", True)):
            outputs["report"] = write_report(rows, outdir)
        return outputs
