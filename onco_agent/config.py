"""Runtime configuration for Onco Agent.

Everything that a deployment might want to move (artifact locations, decision
thresholds, the model the agent runs on) lives here so the rest of the package
can stay free of magic values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Filesystem layout
# --------------------------------------------------------------------------- #

DEFAULT_HOME = Path(os.environ.get("ONCO_AGENT_HOME", Path.cwd() / "artifacts"))


@dataclass(frozen=True)
class Paths:
    home: Path = DEFAULT_HOME

    @property
    def models(self) -> Path:
        return self.home / "models"

    @property
    def reports(self) -> Path:
        return self.home / "reports"

    @property
    def cases(self) -> Path:
        return self.home / "cases"

    @property
    def datasets(self) -> Path:
        return self.home / "datasets"

    def ensure(self) -> "Paths":
        for directory in (self.home, self.models, self.reports, self.cases, self.datasets):
            directory.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths()


# --------------------------------------------------------------------------- #
# Clinical decision policy
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DecisionPolicy:
    """Maps a calibrated probability onto a triage band.

    The band between ``rule_out`` and ``rule_in`` is deliberately wide: in a
    screening context an honest "indeterminate, escalate to a human" is worth
    more than a confident coin flip.
    """

    rule_out: float = 0.15
    rule_in: float = 0.70
    # Minimum cross-validated ROC-AUC before a model is allowed to report at all.
    min_auc_to_serve: float = 0.80

    def band(self, probability: float) -> str:
        if probability < self.rule_out:
            return "negative"
        if probability >= self.rule_in:
            return "positive"
        return "indeterminate"

    def recommendation(self, band: str, modality: str) -> str:
        follow_up = {
            "breast": "diagnostic mammography with targeted ultrasound and, if "
            "discordant, core-needle biopsy",
            "brain": "contrast-enhanced MRI with a neuroradiology read, and "
            "neurosurgical referral if a mass is confirmed",
        }[modality]
        return {
            "negative": "No imaging-derived features suggestive of malignancy. "
            "Continue routine surveillance; re-image on the standard interval.",
            "indeterminate": "Findings are equivocal and the model declines to "
            f"call this case. Escalate for {follow_up}.",
            "positive": "Features are suggestive of malignancy. Expedite "
            f"{follow_up}.",
        }[band]


POLICY = DecisionPolicy()


# --------------------------------------------------------------------------- #
# Agent / LLM configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AgentConfig:
    model: str = os.environ.get("ONCO_AGENT_MODEL", "claude-opus-5")
    max_tokens: int = 16_000
    effort: str = os.environ.get("ONCO_AGENT_EFFORT", "high")
    max_iterations: int = 24
    # Beta flag for server-side fallback on a safety refusal.
    fallback_beta: str = "server-side-fallback-2026-07-01"
    betas: tuple[str, ...] = field(default_factory=lambda: ("server-side-fallback-2026-07-01",))

    @property
    def has_credentials(self) -> bool:
        """True when *some* Anthropic credential is resolvable.

        The SDK also resolves OAuth profiles written by ``ant auth login``, so an
        unset ANTHROPIC_API_KEY on its own does not mean "no credentials".
        """
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return True
        config_dir = Path(
            os.environ.get("ANTHROPIC_CONFIG_DIR", Path.home() / ".config" / "anthropic")
        )
        return (config_dir / "credentials").is_dir() and any(
            (config_dir / "credentials").glob("*.json")
        )


AGENT = AgentConfig()


# --------------------------------------------------------------------------- #
# Model training configuration
# --------------------------------------------------------------------------- #

RANDOM_STATE = 20260807
CV_FOLDS = 5

#: Edge length the MRI feature extractor resamples every slice to.
MRI_IMAGE_SIZE = 160

#: Number of synthetic head phantoms generated per class when no real MRI
#: corpus is supplied. Enough signal to exercise the pipeline end to end.
SYNTHETIC_MRI_PER_CLASS = 240
