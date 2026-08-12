"""Composition feature extraction and calibrator."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .constants import COMPOSITION_FEATURE_NAMES, KD, NEGATIVE, POSITIVE, STANDARD_AA
from .encoder import clean_sequence

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
except ImportError:  # pragma: no cover
    ProteinAnalysis = None  # type: ignore


def _aa_percent(seq: str) -> Dict[str, float]:
    n = max(len(seq), 1)
    return {aa: 100.0 * seq.count(aa) / n for aa in STANDARD_AA}


def _shannon_entropy(seq: str) -> float:
    n = max(len(seq), 1)
    ent = 0.0
    for aa in STANDARD_AA:
        p = seq.count(aa) / n
        if p > 0:
            ent -= p * math.log(p, 2)
    return ent


def _fold_index(seq: str) -> float:
    n = max(len(seq), 1)
    charge = sum(1 if aa in POSITIVE else (-1 if aa in NEGATIVE else 0) for aa in seq) / n
    hydro = sum(KD.get(aa, 0.0) for aa in seq) / n
    return float(2.785 * hydro - abs(charge) - 1.151)


def _isoelectric_point(seq: str) -> float:
    if ProteinAnalysis is None:
        return 7.0
    try:
        return float(ProteinAnalysis(seq).isoelectric_point())
    except Exception:
        return 7.0


def _gravy(seq: str) -> float:
    n = max(len(seq), 1)
    return sum(KD.get(aa, 0.0) for aa in seq) / n


def composition_feature_vector(sequence: str) -> np.ndarray:
    """36-d whole-sequence composition features."""
    seq = clean_sequence(sequence)
    perc = _aa_percent(seq)
    kr = perc["K"] - perc["R"]
    de = perc["D"] - perc["E"]
    kpr = perc["K"] + perc["R"]
    dpe = perc["D"] + perc["E"]
    aro = perc["F"] + perc["W"] + perc["Y"]
    gravy = _gravy(seq)
    feats = [
        kr,
        de,
        float(len(seq)),
        100.0,
        *[perc[aa] for aa in STANDARD_AA],
        kpr,
        dpe,
        kpr - dpe,
        kpr + dpe,
        aro,
        _isoelectric_point(seq),
        (gravy + 4.5) / 9.0,
        (kpr + dpe) / 100.0,
        _fold_index(seq),
        sum(perc[a] for a in "PESQKAG") / 100.0,
        _shannon_entropy(seq),
        sum(perc[a] for a in "VIYFW TCM".replace(" ", "")) / 100.0,
    ]
    return np.asarray(feats, dtype=float)


def composition_feature_dict(sequence: str) -> Dict[str, float]:
    vec = composition_feature_vector(sequence)
    return {name: float(vec[i]) for i, name in enumerate(COMPOSITION_FEATURE_NAMES)}


@dataclass
class CompositionCalibrator:
    """Composition features → solubility logit (logistic or TOP/LOW)."""

    mean: np.ndarray = field(default_factory=lambda: np.zeros(len(COMPOSITION_FEATURE_NAMES)))
    scale: np.ndarray = field(default_factory=lambda: np.ones(len(COMPOSITION_FEATURE_NAMES)))
    coef: np.ndarray = field(default_factory=lambda: np.zeros(len(COMPOSITION_FEATURE_NAMES)))
    intercept: float = 0.0
    mu_top: Optional[np.ndarray] = None
    mu_low: Optional[np.ndarray] = None
    toplow_weights: Optional[np.ndarray] = None
    low_prop: float = 0.2
    top_prop: float = 0.8
    mode: str = "logistic"

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return (X - self.mean) / np.maximum(self.scale, 1e-8)

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.mode == "toplow" and self.mu_top is not None and self.mu_low is not None:
            return self._toplow_logit(X)
        Z = self.transform(X)
        return Z @ self.coef + self.intercept

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_logit(X)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))

    def _toplow_logit(self, X: np.ndarray) -> np.ndarray:
        assert self.mu_low is not None and self.mu_top is not None
        w = self.toplow_weights if self.toplow_weights is not None else np.ones(X.shape[1])
        out = []
        for row in X:
            pred_sum = 0.0
            wt_sum = 0.0
            for i, x in enumerate(row):
                xL, xT = float(self.mu_low[i]), float(self.mu_top[i])
                if xL <= xT:
                    x = min(max(float(x), xL), xT)
                else:
                    x = min(max(float(x), xT), xL)
                denom = (xT - xL) if abs(xT - xL) > 1e-12 else 1e-12
                pred_here = self.low_prop + (self.top_prop - self.low_prop) * ((x - xL) / denom)
                wt = abs(float(w[i]))
                pred_sum += wt * pred_here
                wt_sum += wt
            scaled = (pred_sum / max(wt_sum, 1e-12) - self.low_prop) / max(
                self.top_prop - self.low_prop, 1e-12
            )
            p = float(np.clip(scaled, 1e-6, 1 - 1e-6))
            out.append(math.log(p / (1 - p)))
        return np.asarray(out, dtype=float)

    def score_sequence(self, sequence: str) -> Dict[str, float]:
        X = composition_feature_vector(sequence).reshape(1, -1)
        logit = float(self.predict_logit(X)[0])
        proba = float(self.predict_proba(X)[0])
        return {
            "composition_logit": logit,
            "composition_score": proba,
            "composition_scaled_sol": proba,
        }

    def save(self, path: PathLike) -> None:
        path = Path(path)
        payload = {
            "mode": self.mode,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "low_prop": self.low_prop,
            "top_prop": self.top_prop,
            "feature_names": list(COMPOSITION_FEATURE_NAMES),
        }
        if self.mu_top is not None:
            payload["mu_top"] = self.mu_top.tolist()
        if self.mu_low is not None:
            payload["mu_low"] = self.mu_low.tolist()
        if self.toplow_weights is not None:
            payload["toplow_weights"] = self.toplow_weights.tolist()
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: PathLike) -> "CompositionCalibrator":
        data = json.loads(Path(path).read_text())
        obj = cls(
            mean=np.asarray(data.get("mean", [0.0] * len(COMPOSITION_FEATURE_NAMES)), float),
            scale=np.asarray(data.get("scale", [1.0] * len(COMPOSITION_FEATURE_NAMES)), float),
            coef=np.asarray(data.get("coef", [0.0] * len(COMPOSITION_FEATURE_NAMES)), float),
            intercept=float(data.get("intercept", 0.0)),
            low_prop=float(data.get("low_prop", 0.2)),
            top_prop=float(data.get("top_prop", 0.8)),
            mode=str(data.get("mode", "logistic")),
        )
        if "mu_top" in data:
            obj.mu_top = np.asarray(data["mu_top"], float)
        if "mu_low" in data:
            obj.mu_low = np.asarray(data["mu_low"], float)
        if "toplow_weights" in data:
            obj.toplow_weights = np.asarray(data["toplow_weights"], float)
        return obj

    @classmethod
    def fit_logistic(cls, X: np.ndarray, y: np.ndarray, C: float = 1.0) -> "CompositionCalibrator":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, float)
        y = np.asarray(y).astype(int)
        scaler = StandardScaler()
        Z = scaler.fit_transform(X)
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
        clf.fit(Z, y)
        return cls(
            mean=scaler.mean_.astype(float),
            scale=scaler.scale_.astype(float),
            coef=clf.coef_.ravel().astype(float),
            intercept=float(clf.intercept_[0]),
            mode="logistic",
        )


PathLike = Union[str, Path]
