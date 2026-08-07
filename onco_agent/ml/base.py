"""Shared types for the detectors: predictions, model cards, evaluation."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from onco_agent.config import CV_FOLDS, POLICY, RANDOM_STATE
from onco_agent.__version__ import __version__


@dataclass
class FeatureContribution:
    name: str
    value: float
    #: How far this case sits from the training mean, in training standard
    #: deviations. Sign matters: +2.4 means "much higher than a typical case".
    z_score: float
    #: Signed push toward (positive) or away from (negative) the malignant class.
    contribution: float

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass
class Prediction:
    modality: str
    probability: float
    band: str
    recommendation: str
    top_contributions: list[FeatureContribution] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    model_version: str = ""
    synthetic_training_data: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["probability"] = round(self.probability, 4)
        return payload

    def summary(self) -> str:
        drivers = ", ".join(c.name for c in self.top_contributions[:3]) or "n/a"
        return (
            f"{self.modality}: p(malignant/tumour)={self.probability:.3f} "
            f"-> {self.band.upper()}. Main drivers: {drivers}."
        )


@dataclass
class ModelCard:
    modality: str
    algorithm: str
    training_data: str
    n_samples: int
    n_features: int
    prevalence: float
    metrics: dict[str, float]
    decision_thresholds: dict[str, float]
    limitations: list[str]
    synthetic_training_data: bool
    trained_at: str = ""
    onco_agent_version: str = __version__
    python_version: str = field(default_factory=platform.python_version)

    def __post_init__(self) -> None:
        if not self.trained_at:
            self.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    @property
    def fit_to_serve(self) -> bool:
        return self.metrics.get("roc_auc", 0.0) >= POLICY.min_auc_to_serve

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fit_to_serve"] = self.fit_to_serve
        return payload

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "ModelCard":
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("fit_to_serve", None)
        return cls(**payload)


def cross_validated_metrics(estimator, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Honest out-of-fold metrics. Never report in-sample scores in a model card."""
    folds = min(CV_FOLDS, int(np.bincount(y).min()))
    if folds < 2:
        raise ValueError("need at least 2 examples of each class to cross-validate")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    probabilities = cross_val_predict(
        estimator, X, y, cv=splitter, method="predict_proba"
    )[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "accuracy": float(accuracy_score(y, predictions)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "ppv": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "npv": float(tn / (tn + fn)) if (tn + fn) else 0.0,
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "brier": float(brier_score_loss(y, probabilities)),
        "cv_folds": float(folds),
    }
