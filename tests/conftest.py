"""Shared fixtures.

The whole suite runs against a temporary ONCO_AGENT_HOME so it never touches a
developer's real artifacts directory, and trains the detectors once per session.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

_TMP_HOME = Path(tempfile.mkdtemp(prefix="onco-agent-tests-"))
os.environ["ONCO_AGENT_HOME"] = str(_TMP_HOME)


@pytest.fixture(scope="session")
def home() -> Path:
    return _TMP_HOME


@pytest.fixture(scope="session")
def breast_detector():
    from onco_agent.ml import registry

    return registry.get_breast_detector()


@pytest.fixture(scope="session")
def brain_detector():
    from onco_agent.ml import registry

    return registry.get_brain_detector()


@pytest.fixture(scope="session")
def phantom_slices(home: Path) -> dict[str, Path]:
    """One tumour and one normal phantom, written to disk as 8-bit PNGs."""
    from PIL import Image

    from onco_agent.data.brain import make_phantom

    directory = home / "test_slices"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4242)
    paths: dict[str, Path] = {}
    for name, tumour in (("tumour", True), ("normal", False)):
        path = directory / f"{name}.png"
        Image.fromarray((make_phantom(rng, tumour=tumour) * 255).astype("uint8")).save(path)
        paths[name] = path
    return paths
