"""Brain-tumour detector over MRI slice features.

Model: standardisation followed by a gradient-boosted tree ensemble on the
~50 named descriptors from :mod:`onco_agent.ml.features`. Trees handle the
threshold-like structure of these features (a symmetry score is either
"normal-ish" or "clearly off") better than a linear model, and per-case
attribution comes from the feature's z-score weighted by its ensemble
importance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from onco_agent.config import MRI_IMAGE_SIZE, POLICY, RANDOM_STATE
from onco_agent.data import brain as brain_data
from onco_agent.ml import features as mri_features
from onco_agent.ml.base import (
    FeatureContribution,
    ModelCard,
    Prediction,
    cross_validated_metrics,
)

MODALITY = "brain"

LIMITATIONS = [
    "Operates on a single 2-D slice. A lesion outside the supplied slice is "
    "invisible to it; real reads are volumetric and multi-sequence.",
    "Sequence-agnostic by construction. It does not know whether it is looking "
    "at T1, T1-post-contrast, T2 or FLAIR, and the same lesion looks different "
    "on each.",
    "Binary tumour / no-tumour only. No subtype, grade, or differentiation from "
    "abscess, infarct, demyelination or post-surgical change.",
    "Symmetry features assume an approximately axial, approximately centred "
    "slice. Rotated, sagittal or heavily cropped images degrade it silently.",
]

SYNTHETIC_LIMITATION = (
    "TRAINED ON SYNTHETIC PHANTOMS. This model has never seen a human brain. It "
    "detects the geometric lesion signature of the phantom generator and its "
    "output carries no clinical meaning whatsoever. Retrain with "
    "`onco-agent train --modality brain --brain-data <dir>` before drawing any "
    "conclusion from it."
)


def _build_estimator() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.08,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


@dataclass
class BrainDetector:
    pipeline: Pipeline
    feature_names: list[str]
    card: ModelCard
    training_mean: np.ndarray
    training_std: np.ndarray
    importances: np.ndarray

    # ---------------------------------------------------------------- train #
    @classmethod
    def train(cls, data_dir: str | Path | None = None) -> "BrainDetector":
        dataset = brain_data.load_dataset(data_dir)
        X, names = mri_features.extract_batch(dataset.images)

        metrics = cross_validated_metrics(_build_estimator(), X, dataset.y)
        estimator = _build_estimator()
        estimator.fit(X, dataset.y)

        importances = _attribution_weights(estimator, X, dataset.y)

        limitations = list(LIMITATIONS)
        if dataset.synthetic:
            limitations.insert(0, SYNTHETIC_LIMITATION)

        card = ModelCard(
            modality=MODALITY,
            algorithm=(
                "StandardScaler -> histogram gradient-boosted trees "
                "(250 iters, lr 0.08) on named MRI descriptors"
            ),
            training_data=dataset.provenance,
            n_samples=dataset.n_samples,
            n_features=len(names),
            prevalence=dataset.prevalence,
            metrics=metrics,
            decision_thresholds={
                "rule_out_below": POLICY.rule_out,
                "rule_in_at_or_above": POLICY.rule_in,
            },
            limitations=limitations,
            synthetic_training_data=dataset.synthetic,
        )
        return cls(
            pipeline=estimator,
            feature_names=names,
            card=card,
            training_mean=X.mean(axis=0),
            training_std=X.std(axis=0) + 1e-9,
            importances=importances,
        )

    # -------------------------------------------------------------- predict #
    def predict_image(self, path: str | Path) -> Prediction:
        image = brain_data.load_image(path, size=MRI_IMAGE_SIZE)
        return self.predict_array(image, source=str(path))

    def predict_array(self, image: np.ndarray, source: str = "<array>") -> Prediction:
        extracted = mri_features.extract(image)
        vector = np.array([[extracted[name] for name in self.feature_names]])
        probability = float(self.pipeline.predict_proba(vector)[0, 1])
        band = POLICY.band(probability)

        caveats = list(self._caveats(vector[0], extracted, source))
        if self.card.synthetic_training_data:
            caveats.insert(0, SYNTHETIC_LIMITATION)
        if not self.card.fit_to_serve:
            caveats.insert(
                0, "Model AUC is below the serving threshold; output is unvalidated."
            )

        return Prediction(
            modality=MODALITY,
            probability=probability,
            band=band,
            recommendation=POLICY.recommendation(band, MODALITY),
            top_contributions=self._contributions(vector[0]),
            caveats=caveats,
            model_version=self.card.trained_at,
            synthetic_training_data=self.card.synthetic_training_data,
        )

    def _contributions(self, vector: np.ndarray, top_k: int = 6) -> list[FeatureContribution]:
        """Attribution = how unusual this feature is, scaled by how much the
        ensemble relies on it. A heuristic, unlike the exact linear
        decomposition used for the breast model - labelled as such in reports."""
        z = (vector - self.training_mean) / self.training_std
        weighted = z * self.importances
        order = np.argsort(-np.abs(weighted))[:top_k]
        return [
            FeatureContribution(
                name=self.feature_names[i],
                value=float(vector[i]),
                z_score=float(z[i]),
                contribution=float(weighted[i]),
            )
            for i in order
        ]

    def _caveats(self, vector: np.ndarray, extracted: dict[str, float], source: str):
        z = np.abs((vector - self.training_mean) / self.training_std)
        extreme = [self.feature_names[i] for i in np.nonzero(z > 4.0)[0]]
        if extreme:
            yield (
                f"{source}: out-of-distribution features ("
                + ", ".join(extreme[:5])
                + "). The image may differ in sequence, orientation or "
                "preprocessing from the training corpus."
            )
        if extracted.get("head_area_fraction", 1.0) < 0.15:
            yield (
                "Very little of the frame is occupied by tissue - the image may "
                "be cropped, mostly background, or not a head slice at all."
            )
        if extracted.get("intensity_std", 1.0) < 0.05:
            yield "Near-uniform intensity; the slice may be blank or corrupt."

    # ----------------------------------------------------------- persistence #
    def save(self, directory: Path) -> Path:
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "brain_detector.joblib"
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "feature_names": self.feature_names,
                "card": self.card.as_dict(),
                "training_mean": self.training_mean,
                "training_std": self.training_std,
                "importances": self.importances,
            },
            path,
        )
        self.card.to_json(directory / "brain_model_card.json")
        return path

    @classmethod
    def load(cls, directory: Path) -> "BrainDetector":
        import joblib

        payload = joblib.load(directory / "brain_detector.joblib")
        card_payload = dict(payload["card"])
        card_payload.pop("fit_to_serve", None)
        return cls(
            pipeline=payload["pipeline"],
            feature_names=payload["feature_names"],
            card=ModelCard(**card_payload),
            training_mean=payload["training_mean"],
            training_std=payload["training_std"],
            importances=payload["importances"],
        )


def _univariate_discriminability(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|2 * AUC - 1| per feature, via rank statistics. Cheap and robust."""
    from scipy.stats import rankdata

    positive, negative = int(y.sum()), int((1 - y).sum())
    if positive == 0 or negative == 0:
        return np.zeros(X.shape[1])

    scores = np.empty(X.shape[1])
    for column in range(X.shape[1]):
        ranks = rankdata(X[:, column])
        auc = (ranks[y == 1].sum() - positive * (positive + 1) / 2.0) / (positive * negative)
        scores[column] = abs(2.0 * auc - 1.0)
    return scores


def _attribution_weights(estimator: Pipeline, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights used to rank per-case feature attributions.

    Permutation importance alone is degenerate here: these features are highly
    redundant, so permuting any single one barely moves AUC and the mass
    collapses onto one arbitrary survivor. Blending it with each feature's
    standalone discriminability gives a vector that reflects both what the
    ensemble leans on and what actually separates the classes.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        estimator, X, y, n_repeats=5, random_state=RANDOM_STATE, scoring="roc_auc"
    )
    permuted = np.clip(result.importances_mean, 0.0, None)
    if permuted.sum() > 0:
        permuted = permuted / permuted.sum()

    univariate = _univariate_discriminability(X, y)
    if univariate.sum() > 0:
        univariate = univariate / univariate.sum()

    blended = 0.5 * permuted + 0.5 * univariate
    total = blended.sum()
    if total <= 0:
        return np.full(X.shape[1], 1.0 / X.shape[1])
    return blended / total
