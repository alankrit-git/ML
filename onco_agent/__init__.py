"""Onco Agent - an agentic AI application for breast cancer and brain tumor detection.

Onco Agent couples two machine-learning detectors (a tabular breast-cancer
classifier over fine-needle-aspirate morphometry, and an MRI brain-tumor
classifier over hand-engineered image features) with a Claude-driven agent loop
that plans the workup, calls the detectors as tools, cross-checks their output
and writes a structured case report.

RESEARCH / EDUCATIONAL USE ONLY. Onco Agent is not a medical device and must
never be used to make or defer a clinical decision. See DISCLAIMER.
"""

from onco_agent.__version__ import __version__

DISCLAIMER = (
    "Onco Agent is a research and educational prototype. It is NOT a medical "
    "device, has not been clinically validated, and must not be used to "
    "diagnose, treat, or triage any patient. Every output requires review by a "
    "qualified clinician."
)

__all__ = ["__version__", "DISCLAIMER"]
