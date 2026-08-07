"""Model registry: lazy load-or-train, with an in-process cache.

Tools call into this rather than constructing detectors themselves, so the
first tool call in a fresh install trains and persists the models instead of
failing.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from onco_agent.config import PATHS
from onco_agent.ml.brain_model import BrainDetector
from onco_agent.ml.breast_model import BreastDetector

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CACHE: dict[str, object] = {}


def _model_dir() -> Path:
    return PATHS.ensure().models


def get_breast_detector(*, retrain: bool = False) -> BreastDetector:
    with _LOCK:
        if not retrain and "breast" in _CACHE:
            return _CACHE["breast"]  # type: ignore[return-value]

        directory = _model_dir()
        if not retrain and (directory / "breast_detector.joblib").exists():
            try:
                detector = BreastDetector.load(directory)
            except Exception as exc:  # corrupt or version-skewed artifact
                log.warning("could not load breast detector (%s); retraining", exc)
                detector = BreastDetector.train()
                detector.save(directory)
        else:
            log.info("training breast detector")
            detector = BreastDetector.train()
            detector.save(directory)

        _CACHE["breast"] = detector
        return detector


def get_brain_detector(
    *, retrain: bool = False, data_dir: str | Path | None = None
) -> BrainDetector:
    with _LOCK:
        if not retrain and data_dir is None and "brain" in _CACHE:
            return _CACHE["brain"]  # type: ignore[return-value]

        directory = _model_dir()
        should_train = retrain or data_dir is not None
        if not should_train and (directory / "brain_detector.joblib").exists():
            try:
                detector = BrainDetector.load(directory)
            except Exception as exc:
                log.warning("could not load brain detector (%s); retraining", exc)
                detector = BrainDetector.train(data_dir)
                detector.save(directory)
        else:
            log.info("training brain detector (data_dir=%s)", data_dir)
            detector = BrainDetector.train(data_dir)
            detector.save(directory)

        _CACHE["brain"] = detector
        return detector


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
