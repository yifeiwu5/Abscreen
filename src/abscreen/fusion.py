"""Coupled fusion of composition / intrinsic / local / Ab channels."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .constants import CHANNEL_FEATURE_NAMES


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class CoupledFusion:
    """Joint fusion over composition / intrinsic / local / Ab channel features."""

    mean: np.ndarray = field(default_factory=lambda: np.zeros(len(CHANNEL_FEATURE_NAMES)))
    scale: np.ndarray = field(default_factory=lambda: np.ones(len(CHANNEL_FEATURE_NAMES)))
    coef: np.ndarray = field(default_factory=lambda: np.zeros(len(CHANNEL_FEATURE_NAMES)))
    intercept: float = 0.0
    feature_names: List[str] = field(default_factory=lambda: list(CHANNEL_FEATURE_NAMES))
    mode: str = "logistic"
    ridge_coef: Optional[np.ndarray] = None
    ridge_intercept: float = 0.0
    use_ridge_score: bool = False

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return (X - self.mean) / np.maximum(self.scale, 1e-8)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)
        Z = self.transform(X)
        if self.use_ridge_score and self.ridge_coef is not None:
            yhat = Z @ self.ridge_coef + self.ridge_intercept
            prob = np.clip(yhat / 100.0, 0.0, 1.5)
        else:
            logits = Z @ self.coef + self.intercept
            prob = _sigmoid(logits)
        return prob.reshape(-1) if single else prob

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)
        Z = self.transform(X)
        logits = Z @ self.coef + self.intercept
        return logits.reshape(-1) if single else logits

    def to_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
            "feature_names": list(self.feature_names),
            "ridge_coef": None if self.ridge_coef is None else self.ridge_coef.tolist(),
            "ridge_intercept": float(self.ridge_intercept),
            "use_ridge_score": bool(self.use_ridge_score),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CoupledFusion":
        def arr(key, default=None):
            v = d.get(key, default)
            return None if v is None else np.asarray(v, dtype=float)

        names = list(d.get("feature_names") or CHANNEL_FEATURE_NAMES)
        return cls(
            mean=arr("mean", np.zeros(len(names))),
            scale=arr("scale", np.ones(len(names))),
            coef=arr("coef", np.zeros(len(names))),
            intercept=float(d.get("intercept", 0.0)),
            feature_names=names,
            mode=str(d.get("mode", "logistic")),
            ridge_coef=arr("ridge_coef"),
            ridge_intercept=float(d.get("ridge_intercept", 0.0)),
            use_ridge_score=bool(d.get("use_ridge_score", False)),
        )

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CoupledFusion":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y_binary: np.ndarray,
        y_pct: Optional[np.ndarray] = None,
        C: float = 0.5,
        ridge_alpha: float = 1.0,
        use_ridge_score: bool = False,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "CoupledFusion":
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=float)
        y_binary = np.asarray(y_binary, dtype=int)
        names = list(feature_names or CHANNEL_FEATURE_NAMES)
        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        clf = LogisticRegression(max_iter=2000, C=C, solver="lbfgs")
        clf.fit(Z, y_binary)

        ridge_coef = None
        ridge_intercept = 0.0
        if y_pct is not None:
            reg = Ridge(alpha=ridge_alpha).fit(Z, np.asarray(y_pct, dtype=float))
            ridge_coef = reg.coef_.astype(float)
            ridge_intercept = float(reg.intercept_)

        return cls(
            mean=scaler.mean_.astype(float),
            scale=scaler.scale_.astype(float),
            coef=clf.coef_.reshape(-1).astype(float),
            intercept=float(clf.intercept_[0]),
            feature_names=names,
            mode="ridge" if use_ridge_score else "logistic",
            ridge_coef=ridge_coef,
            ridge_intercept=ridge_intercept,
            use_ridge_score=use_ridge_score,
        )
