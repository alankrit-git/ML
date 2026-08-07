"""Breast-cancer detector over WDBC fine-needle-aspirate morphometry.

Model: standardisation followed by L2 logistic regression. Chosen over a
gradient-boosted ensemble deliberately — it is within noise of the tree models
on this dataset (~0.99 out-of-fold AUC), produces well-calibrated probabilities
without a separate calibration step, and gives per-feature signed contributions
the agent can quote back to a clinician.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from onco_agent.config import POLICY, RANDOM_STATE
from onco_agent.data import breast as breast_data
from onco_agent.ml.base import (
    FeatureContribution,
    ModelCard,
    Prediction,
    cross_validated_metrics,
)

MODALITY = "breast"

LIMITATIONS = [
    "Trained on a single-institution 1990s dataset (WDBC); nuclear morphometry "
    "from a modern digital-pathology pipeline may be distributed differently.",
    "Consumes pre-computed morphometric features, not slide images. It cannot "
    "detect a segmentation or measurement error upstream of itself.",
    "The cohort is small (569 cases) and not demographically representative; "
    "subgroup performance is unmeasured.",
    "Predicts the malignancy of a sampled lesion. It says nothing about stage, "
    "receptor status, or whether the sample was taken from the right place.",
]


def _build_estimator() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.3,
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


@dataclass
class BreastDetector:
    pipeline: Pipeline
    feature_names: list[str]
    card: ModelCard
    training_mean: np.ndarray
    training_std: np.ndarray

    # ---------------------------------------------------------------- train #
    @classmethod
    def train(cls) -> "BreastDetector":
        dataset = breast_data.load_dataset()
        estimator = _build_estimator()
        metrics = cross_validated_metrics(_build_estimator(), dataset.X, dataset.y)
        estimator.fit(dataset.X, dataset.y)

        card = ModelCard(
            modality=MODALITY,
            algorithm="StandardScaler -> L2 logistic regression (C=0.3, balanced)",
            training_data=dataset.description,
            n_samples=dataset.n_samples,
            n_features=len(dataset.feature_names),
            prevalence=dataset.prevalence,
            metrics=metrics,
            decision_thresholds={
                "rule_out_below": POLICY.rule_out,
                "rule_in_at_or_above": POLICY.rule_in,
            },
            limitations=LIMITATIONS,
            synthetic_training_data=False,
        )
        return cls(
            pipeline=estimator,
            feature_names=list(dataset.feature_names),
            card=card,
            training_mean=dataset.X.mean(axis=0),
            training_std=dataset.X.std(axis=0) + 1e-9,
        )

    # -------------------------------------------------------------- predict #
    def _vector(self, features: dict[str, float]) -> np.ndarray:
        missing = [name for name in self.feature_names if name not in features]
        if missing:
            raise KeyError(
                f"missing {len(missing)} required feature(s), first few: "
                f"{missing[:5]}. Expected all of: {', '.join(self.feature_names)}"
            )
        return np.array([[float(features[name]) for name in self.feature_names]])

    def predict(self, features: dict[str, float]) -> Prediction:
        vector = self._vector(features)
        probability = float(self.pipeline.predict_proba(vector)[0, 1])
        band = POLICY.band(probability)

        contributions = self._contributions(vector[0])
        caveats = list(self._caveats(vector[0]))
        if not self.card.fit_to_serve:
            caveats.insert(
                0,
                "Model AUC is below the serving threshold; treat this output as "
                "unvalidated.",
            )

        return Prediction(
            modality=MODALITY,
            probability=probability,
            band=band,
            recommendation=POLICY.recommendation(band, MODALITY),
            top_contributions=contributions,
            caveats=caveats,
            model_version=self.card.trained_at,
            synthetic_training_data=False,
        )

    def _contributions(self, vector: np.ndarray, top_k: int = 6) -> list[FeatureContribution]:
        """Signed log-odds contribution of each feature for this specific case.

        For a linear model on standardised inputs, the contribution of feature i
        is exactly coef_i * z_i, so these numbers sum (with the intercept) to the
        predicted log-odds. No post-hoc approximation involved.
        """
        scaler: StandardScaler = self.pipeline.named_steps["scale"]
        classifier: LogisticRegression = self.pipeline.named_steps["clf"]
        standardised = scaler.transform(vector.reshape(1, -1))[0]
        weighted = classifier.coef_[0] * standardised

        order = np.argsort(-np.abs(weighted))[:top_k]
        return [
            FeatureContribution(
                name=self.feature_names[i],
                value=float(vector[i]),
                z_score=float((vector[i] - self.training_mean[i]) / self.training_std[i]),
                contribution=float(weighted[i]),
            )
            for i in order
        ]

    def _caveats(self, vector: np.ndarray):
        z = np.abs((vector - self.training_mean) / self.training_std)
        extreme = [self.feature_names[i] for i in np.nonzero(z > 4.0)[0]]
        if extreme:
            yield (
                "Out-of-distribution input: "
                + ", ".join(extreme[:5])
                + " sit more than 4 SD from the training mean. The probability is "
                "an extrapolation."
            )
        if (vector < 0).any():
            yield "Negative values supplied for measurements that are non-negative by construction; check the feature extraction upstream."

    # ------------------------------------------------------------ reference #
    def reference_case(self, index: int) -> dict[str, float]:
        """A real WDBC case by row index - handy for demos and smoke tests."""
        dataset = breast_data.load_dataset()
        if not 0 <= index < dataset.n_samples:
            raise IndexError(
                f"case index {index} out of range (0..{dataset.n_samples - 1})"
            )
        return {name: float(v) for name, v in zip(self.feature_names, dataset.X[index])}

    def reference_label(self, index: int) -> int:
        return int(breast_data.load_dataset().y[index])

    # ----------------------------------------------------------- persistence #
    def save(self, directory: Path) -> Path:
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "breast_detector.joblib"
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "feature_names": self.feature_names,
                "card": self.card.as_dict(),
                "training_mean": self.training_mean,
                "training_std": self.training_std,
            },
            path,
        )
        self.card.to_json(directory / "breast_model_card.json")
        return path

    @classmethod
    def load(cls, directory: Path) -> "BreastDetector":
        import joblib

        payload = joblib.load(directory / "breast_detector.joblib")
        card_payload = dict(payload["card"])
        card_payload.pop("fit_to_serve", None)
        return cls(
            pipeline=payload["pipeline"],
            feature_names=payload["feature_names"],
            card=ModelCard(**card_payload),
            training_mean=payload["training_mean"],
            training_std=payload["training_std"],
        )
