from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class SequenceRecord:
    sequence_id: str
    sequence: str
    description: str = ""


@dataclass
class ResidueProfile:
    position: int
    residue: str
    hydrophobicity: float
    charge: float
    aromaticity: float
    beta_propensity: float
    disorder_propensity: float
    local_hydrophobicity: float
    local_charge: float
    local_aromaticity: float
    local_beta: float
    intrinsic_score: float
    pattern_score: float
    gatekeeping_score: float
    risk_score: float


@dataclass
class ScoreResult:
    sequence_id: str
    length: int
    sequence: str
    hydrophobicity_score: float
    charge_score: float
    isoelectric_point: float
    aggregation_risk_score: float
    solubility_score: float
    abscreen_score: float
    confidence_score: float
    risk_flags: List[str] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)
    reference: Dict[str, Dict[str, float]] = field(default_factory=dict)
    profile: List[ResidueProfile] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)
