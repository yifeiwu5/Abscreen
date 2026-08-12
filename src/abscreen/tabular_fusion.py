"""Serializable tabular fusion heads (logistic / HistGradientBoosting)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .constants import CHANNEL_FEATURE_NAMES
from .fusion import CoupledFusion, _sigmoid

PathLike = Union[str, Path]


@dataclass
class TabularFusion:
    """Deployable fusion over channel features; supports linear or HGB."""

    kind: str = "logistic"  # logistic | elasticnet | hgb
    feature_names: List[str] = field(default_factory=lambda: list(CHANNEL_FEATURE_NAMES))
    # linear fields
    mean: Optional[np.ndarray] = None
    scale: Optional[np.ndarray] = None
    coef: Optional[np.ndarray] = None
    intercept: float = 0.0
    # hgb blob path (relative to artifacts) or in-memory estimator
    hgb_path: str = "fusion_hgb.joblib"
    _estimator: Any = field(default=None, repr=False, compare=False)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.mean is None or self.scale is None:
            return X
        return (X - self.mean) / np.maximum(self.scale, 1e-8)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)
        if self.kind == "hgb":
            est = self._ensure_estimator()
            if hasattr(est, "predict_proba"):
                prob = est.predict_proba(X)[:, 1]
            else:
                prob = est.predict(X)
            prob = np.asarray(prob, dtype=float)
        else:
            Z = self.transform(X)
            logits = Z @ self.coef + self.intercept
            prob = _sigmoid(logits)
        return prob.reshape(-1) if single else prob

    def _ensure_estimator(self):
        if self._estimator is not None:
            return self._estimator
        raise RuntimeError("HGB estimator not loaded; call load() from artifacts dir")

    def to_dict(self) -> Dict:
        return {
            "kind": self.kind,
            "feature_names": list(self.feature_names),
            "mean": None if self.mean is None else self.mean.tolist(),
            "scale": None if self.scale is None else self.scale.tolist(),
            "coef": None if self.coef is None else self.coef.tolist(),
            "intercept": float(self.intercept),
            "hgb_path": self.hgb_path,
        }

    def save(self, artifacts_dir: PathLike) -> None:
        root = Path(artifacts_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "tabular_fusion.json").write_text(json.dumps(self.to_dict(), indent=2))
        # Keep CoupledFusion-compatible copy for linear heads
        if self.kind != "hgb" and self.coef is not None and self.mean is not None:
            CoupledFusion(
                mean=self.mean,
                scale=self.scale if self.scale is not None else np.ones_like(self.mean),
                coef=self.coef,
                intercept=self.intercept,
                feature_names=list(self.feature_names),
                mode="logistic",
            ).save(root / "coupled_fusion.json")
        if self.kind == "hgb" and self._estimator is not None:
            import joblib

            joblib.dump(self._estimator, root / self.hgb_path)

    @classmethod
    def load(cls, artifacts_dir: PathLike) -> "TabularFusion":
        root = Path(artifacts_dir)
        meta_path = root / "tabular_fusion.json"
        if meta_path.exists():
            d = json.loads(meta_path.read_text())
            obj = cls(
                kind=str(d.get("kind", "logistic")),
                feature_names=list(d.get("feature_names") or CHANNEL_FEATURE_NAMES),
                mean=None if d.get("mean") is None else np.asarray(d["mean"], float),
                scale=None if d.get("scale") is None else np.asarray(d["scale"], float),
                coef=None if d.get("coef") is None else np.asarray(d["coef"], float),
                intercept=float(d.get("intercept", 0.0)),
                hgb_path=str(d.get("hgb_path", "fusion_hgb.joblib")),
            )
            if obj.kind == "hgb":
                import joblib

                obj._estimator = joblib.load(root / obj.hgb_path)
            return obj
        # fallback: classic CoupledFusion
        fuse = CoupledFusion.load(root / "coupled_fusion.json")
        return cls(
            kind="logistic",
            feature_names=list(fuse.feature_names),
            mean=fuse.mean,
            scale=fuse.scale,
            coef=fuse.coef,
            intercept=fuse.intercept,
        )

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str],
        kind: str = "logistic",
        C: float = 0.5,
        l1_ratio: float = 0.0,
        max_iter: int = 2000,
        hgb_params: Optional[Dict] = None,
    ) -> "TabularFusion":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        names = list(feature_names)

        if kind == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier

            params = {
                "max_depth": 4,
                "learning_rate": 0.08,
                "max_iter": 200,
                "l2_regularization": 1.0,
                "min_samples_leaf": 20,
                "random_state": 42,
            }
            if hgb_params:
                params.update(hgb_params)
            est = HistGradientBoostingClassifier(**params)
            est.fit(X, y)
            return cls(kind="hgb", feature_names=names, _estimator=est)

        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        if kind == "elasticnet":
            clf = LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=float(l1_ratio),
                C=float(C),
                max_iter=max_iter,
                random_state=42,
            )
        else:
            clf = LogisticRegression(penalty="l2", solver="lbfgs", C=float(C), max_iter=max_iter)
        clf.fit(Z, y)
        return cls(
            kind=kind,
            feature_names=names,
            mean=scaler.mean_.astype(float),
            scale=scaler.scale_.astype(float),
            coef=clf.coef_.reshape(-1).astype(float),
            intercept=float(clf.intercept_[0]),
        )
