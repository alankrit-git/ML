"""Breast-cancer training data.

Source: the Wisconsin Diagnostic Breast Cancer (WDBC) study — 569 fine-needle
aspirate cases described by 30 morphometric features computed from digitised
slide images (10 base measurements x mean / standard-error / worst). It ships
with scikit-learn, so training works offline.

Label convention throughout Onco Agent: **1 = malignant, 0 = benign**. Note this
is the inverse of scikit-learn's own encoding (where 0 is malignant), and the
loader below flips it. Getting this backwards silently inverts every downstream
probability, so it is asserted in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer


@dataclass(frozen=True)
class BreastDataset:
    X: np.ndarray
    y: np.ndarray  # 1 = malignant, 0 = benign
    feature_names: list[str]
    description: str

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def prevalence(self) -> float:
        return float(self.y.mean())


def _normalise(name: str) -> str:
    """`mean radius` -> `radius_mean`, matching the canonical WDBC naming."""
    parts = name.split()
    if parts[0] in {"mean", "worst"}:
        return "_".join(parts[1:]) + "_" + parts[0]
    if name.endswith(" error"):
        return name[: -len(" error")].replace(" ", "_") + "_se"
    return name.replace(" ", "_")


def load_dataset() -> BreastDataset:
    raw = load_breast_cancer()
    # sklearn: target 0 = malignant, 1 = benign. Flip to our convention.
    y = 1 - raw.target.astype(int)
    feature_names = [_normalise(n) for n in raw.feature_names]
    return BreastDataset(
        X=raw.data.astype(float),
        y=y,
        feature_names=feature_names,
        description=(
            "Wisconsin Diagnostic Breast Cancer (WDBC): 569 fine-needle aspirate "
            "cases, 30 nuclear morphometry features derived from digitised slide "
            "images. Labels: 1 = malignant, 0 = benign."
        ),
    )


#: The subset a clinician-facing summary leads with. These carry most of the
#: discriminative signal and are the ones a pathologist would actually quote.
HEADLINE_FEATURES = (
    "concave_points_worst",
    "perimeter_worst",
    "radius_worst",
    "area_worst",
    "concavity_mean",
    "texture_worst",
)
