"""Tests for the two detectors and the data they are trained on."""

from __future__ import annotations

import numpy as np
import pytest

from onco_agent.config import POLICY
from onco_agent.data import breast as breast_data
from onco_agent.data.brain import make_phantom, make_synthetic_dataset
from onco_agent.ml import features


# --------------------------------------------------------------------------- #
# Label convention
# --------------------------------------------------------------------------- #


def test_breast_labels_are_malignant_positive():
    """1 must mean malignant. Getting this backwards inverts every probability."""
    dataset = breast_data.load_dataset()
    assert set(np.unique(dataset.y)) == {0, 1}
    # WDBC is ~37% malignant. If the flip were missed we would see ~63%.
    assert 0.30 < dataset.prevalence < 0.45

    # A malignant case must have larger nuclei than a benign one, on average.
    radius = dataset.X[:, dataset.feature_names.index("radius_mean")]
    assert radius[dataset.y == 1].mean() > radius[dataset.y == 0].mean()


def test_breast_feature_names_are_canonical():
    names = breast_data.load_dataset().feature_names
    assert "radius_mean" in names
    assert "radius_se" in names
    assert "concave_points_worst" in names
    assert len(names) == 30
    assert all(" " not in name for name in names)


# --------------------------------------------------------------------------- #
# Breast detector
# --------------------------------------------------------------------------- #


def test_breast_detector_metrics_clear_the_serving_bar(breast_detector):
    metrics = breast_detector.card.metrics
    assert metrics["roc_auc"] > 0.95
    assert metrics["sensitivity"] > 0.90
    assert breast_detector.card.fit_to_serve
    assert not breast_detector.card.synthetic_training_data


def test_breast_detector_separates_known_cases(breast_detector):
    dataset = breast_data.load_dataset()
    malignant = np.flatnonzero(dataset.y == 1)[:15]
    benign = np.flatnonzero(dataset.y == 0)[:15]

    malignant_probabilities = [
        breast_detector.predict(breast_detector.reference_case(int(i))).probability
        for i in malignant
    ]
    benign_probabilities = [
        breast_detector.predict(breast_detector.reference_case(int(i))).probability
        for i in benign
    ]
    assert np.mean(malignant_probabilities) > 0.8
    assert np.mean(benign_probabilities) < 0.2


def test_breast_contributions_decompose_the_log_odds(breast_detector):
    """For a linear model the reported contributions are exact, not approximate."""
    case = breast_detector.reference_case(0)
    prediction = breast_detector.predict(case)

    vector = np.array([[case[name] for name in breast_detector.feature_names]])
    scaler = breast_detector.pipeline.named_steps["scale"]
    classifier = breast_detector.pipeline.named_steps["clf"]
    standardised = scaler.transform(vector)[0]
    total = float((classifier.coef_[0] * standardised).sum() + classifier.intercept_[0])
    logit = float(np.log(prediction.probability / (1 - prediction.probability)))
    assert total == pytest.approx(logit, abs=1e-6)

    # Reported contributions are the largest-magnitude terms of that sum.
    assert prediction.top_contributions
    magnitudes = [abs(c.contribution) for c in prediction.top_contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_breast_detector_rejects_incomplete_input(breast_detector):
    with pytest.raises(KeyError, match="missing"):
        breast_detector.predict({"radius_mean": 14.0})


def test_breast_detector_flags_out_of_distribution_input(breast_detector):
    case = breast_detector.reference_case(0)
    case["radius_mean"] = case["radius_mean"] * 25
    prediction = breast_detector.predict(case)
    assert any("out-of-distribution" in caveat.lower() for caveat in prediction.caveats)


def test_breast_detector_round_trips_through_disk(breast_detector, home, tmp_path):
    from onco_agent.ml.breast_model import BreastDetector

    breast_detector.save(tmp_path)
    reloaded = BreastDetector.load(tmp_path)
    case = breast_detector.reference_case(3)
    assert reloaded.predict(case).probability == pytest.approx(
        breast_detector.predict(case).probability
    )
    assert reloaded.card.trained_at == breast_detector.card.trained_at


# --------------------------------------------------------------------------- #
# MRI features
# --------------------------------------------------------------------------- #


def test_feature_extraction_is_stable_and_finite():
    rng = np.random.default_rng(1)
    image = make_phantom(rng, tumour=True)
    first = features.extract(image)
    second = features.extract(image)
    assert first == second
    assert all(np.isfinite(v) for v in first.values())
    assert set(first) == set(features.feature_names())


def test_contrast_normalisation_is_near_idempotent():
    """Re-normalising an already-stretched slice must be a no-op to well within
    one 8-bit greyscale level (1/255), so a double-normalised image cannot drift
    into different features. Clipping ties leave a ~1e-7 residual, not zero."""
    rng = np.random.default_rng(2)
    image = make_phantom(rng, tumour=False)
    once = features.normalise_contrast(image)
    twice = features.normalise_contrast(once)
    assert np.abs(once - twice).max() < 1e-5


def test_extraction_rejects_non_2d_input():
    with pytest.raises(ValueError, match="2-D"):
        features.extract(np.zeros((8, 8, 3)))


def test_symmetry_feature_responds_to_a_lesion():
    """A tumour phantom must be measurably less symmetric than a normal one."""
    rng = np.random.default_rng(3)
    normal = [features.extract(make_phantom(rng, tumour=False))["quadrant_spread"] for _ in range(12)]
    tumour = [features.extract(make_phantom(rng, tumour=True))["quadrant_spread"] for _ in range(12)]
    assert np.mean(tumour) > np.mean(normal)


# --------------------------------------------------------------------------- #
# Brain detector
# --------------------------------------------------------------------------- #


def test_synthetic_dataset_is_labelled_synthetic():
    dataset = make_synthetic_dataset(per_class=5)
    assert dataset.synthetic
    assert dataset.prevalence == pytest.approx(0.5)
    assert "SYNTHETIC" in dataset.provenance


def test_brain_card_shouts_about_synthetic_training(brain_detector):
    assert brain_detector.card.synthetic_training_data
    assert any("SYNTHETIC" in limitation for limitation in brain_detector.card.limitations)


def test_brain_detector_classifies_held_out_phantoms(brain_detector):
    rng = np.random.default_rng(9090)
    correct = 0
    for _ in range(12):
        for tumour in (True, False):
            prediction = brain_detector.predict_array(make_phantom(rng, tumour=tumour))
            correct += (prediction.probability >= 0.5) == tumour
    assert correct >= 22  # >= 92% on 24 held-out phantoms


def test_brain_prediction_survives_the_png_round_trip(brain_detector, phantom_slices):
    """Regression: training on floats while serving 8-bit files caused a normal
    slice to score 1.000. Array and on-disk predictions must agree."""
    from onco_agent.data.brain import load_image

    for name, path in phantom_slices.items():
        from_disk = brain_detector.predict_image(path).probability
        from_array = brain_detector.predict_array(load_image(path)).probability
        assert from_disk == pytest.approx(from_array, abs=1e-9)
        expected = name == "tumour"
        assert (from_disk >= 0.5) == expected, f"{name} slice misclassified: {from_disk:.3f}"


def test_brain_detector_always_carries_the_synthetic_caveat(brain_detector, phantom_slices):
    prediction = brain_detector.predict_image(phantom_slices["normal"])
    assert prediction.synthetic_training_data
    assert any("SYNTHETIC" in caveat for caveat in prediction.caveats)


def test_brain_detector_flags_a_blank_slice(brain_detector):
    prediction = brain_detector.predict_array(np.zeros((160, 160)))
    assert prediction.caveats


def test_brain_detector_round_trips_through_disk(brain_detector, tmp_path, phantom_slices):
    from onco_agent.ml.brain_model import BrainDetector

    brain_detector.save(tmp_path)
    reloaded = BrainDetector.load(tmp_path)
    assert reloaded.predict_image(phantom_slices["tumour"]).probability == pytest.approx(
        brain_detector.predict_image(phantom_slices["tumour"]).probability
    )


# --------------------------------------------------------------------------- #
# Decision policy
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.0, "negative"), (0.1499, "negative"), (0.15, "indeterminate"),
     (0.5, "indeterminate"), (0.6999, "indeterminate"), (0.70, "positive"), (1.0, "positive")],
)
def test_triage_bands(probability, expected):
    assert POLICY.band(probability) == expected


def test_indeterminate_band_escalates_rather_than_reassuring():
    for modality in ("breast", "brain"):
        text = POLICY.recommendation("indeterminate", modality).lower()
        assert "escalate" in text
        assert "no imaging-derived features" not in text
