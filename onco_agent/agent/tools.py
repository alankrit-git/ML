"""The agent's tool surface.

Each function here is both a Claude tool (via ``@beta_tool``, which derives the
JSON schema from the signature and docstring) and a plain Python function the
offline planner and the tests call directly. Tools return JSON strings so the
model gets structured, quotable output rather than prose it has to re-parse.

Every call is appended to :data:`CALL_LOG` so a run can be replayed into the
case report - the audit trail is a first-class output, not a debug aid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anthropic import beta_tool

from onco_agent import DISCLAIMER
from onco_agent.agent import knowledge
from onco_agent.config import PATHS
from onco_agent.data import brain as brain_data
from onco_agent.data import breast as breast_data
from onco_agent.ml import registry


# --------------------------------------------------------------------------- #
# Audit trail
# --------------------------------------------------------------------------- #


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: str

    def short_result(self, limit: int = 400) -> str:
        return self.result if len(self.result) <= limit else self.result[:limit] + " ..."


CALL_LOG: list[ToolCall] = []


def reset_call_log() -> None:
    CALL_LOG.clear()


def _record(name: str, arguments: dict[str, Any], payload: Any) -> str:
    text = json.dumps(payload, indent=2, default=str)
    CALL_LOG.append(ToolCall(name=name, arguments=arguments, result=text))
    return text


def _error(name: str, arguments: dict[str, Any], message: str, **extra: Any) -> str:
    return _record(name, arguments, {"error": message, **extra})


# --------------------------------------------------------------------------- #
# Breast tools
# --------------------------------------------------------------------------- #


@beta_tool
def screen_breast_case(features_json: str) -> str:
    """Score a breast fine-needle-aspirate case for malignancy.

    Runs the Onco Agent breast detector over WDBC-style nuclear morphometry and
    returns a calibrated probability, a triage band (negative / indeterminate /
    positive), the features that drove the result, and any data-quality caveats.

    Args:
        features_json: JSON object mapping all 30 WDBC feature names to numbers,
            e.g. {"radius_mean": 17.99, "texture_mean": 10.38, ...}. Use
            get_breast_reference_case to obtain a well-formed example, and
            describe_model to list the exact names required.
    """
    arguments = {"features_json": features_json[:200]}
    try:
        features = json.loads(features_json)
    except json.JSONDecodeError as exc:
        return _error("screen_breast_case", arguments, f"features_json is not valid JSON: {exc}")
    if not isinstance(features, dict):
        return _error("screen_breast_case", arguments, "features_json must be a JSON object")

    detector = registry.get_breast_detector()
    try:
        prediction = detector.predict({k: float(v) for k, v in features.items()})
    except (KeyError, TypeError, ValueError) as exc:
        return _error(
            "screen_breast_case",
            arguments,
            str(exc),
            required_features=detector.feature_names,
        )
    return _record("screen_breast_case", arguments, prediction.as_dict())


@beta_tool
def get_breast_reference_case(case_index: int) -> str:
    """Fetch one real WDBC reference case by row index, with its ground-truth label.

    Useful for demonstrations and for sanity-checking the detector against known
    outcomes. Valid indices are 0-568.

    Args:
        case_index: Row index into the WDBC dataset.
    """
    arguments = {"case_index": case_index}
    detector = registry.get_breast_detector()
    try:
        features = detector.reference_case(int(case_index))
        label = detector.reference_label(int(case_index))
    except (IndexError, ValueError) as exc:
        return _error("get_breast_reference_case", arguments, str(exc))

    return _record(
        "get_breast_reference_case",
        arguments,
        {
            "case_index": int(case_index),
            "ground_truth": "malignant" if label else "benign",
            "features": {k: round(v, 5) for k, v in features.items()},
            "note": "Ground truth is shown for evaluation. Do not let it bias "
            "the reading - score the case, then compare.",
        },
    )


@beta_tool
def list_breast_reference_cases(label: str = "any", limit: int = 10) -> str:
    """List WDBC reference case indices, optionally filtered by ground-truth label.

    Args:
        label: "malignant", "benign", or "any".
        limit: Maximum number of indices to return (1-100).
    """
    arguments = {"label": label, "limit": limit}
    dataset = breast_data.load_dataset()
    wanted = {"malignant": 1, "benign": 0}.get(str(label).lower())
    limit = max(1, min(int(limit), 100))

    indices = [
        i for i in range(dataset.n_samples) if wanted is None or int(dataset.y[i]) == wanted
    ][:limit]
    return _record(
        "list_breast_reference_cases",
        arguments,
        {
            "total_cases": dataset.n_samples,
            "malignant_prevalence": round(dataset.prevalence, 4),
            "case_indices": indices,
            "headline_features": list(breast_data.HEADLINE_FEATURES),
        },
    )


# --------------------------------------------------------------------------- #
# Brain tools
# --------------------------------------------------------------------------- #


@beta_tool
def screen_brain_mri(image_path: str) -> str:
    """Score a single brain-MRI slice for the presence of a tumour.

    Extracts intensity, texture, left/right symmetry, radial-profile and focal
    blob features from the slice, then returns a calibrated probability, a
    triage band, the features that drove the result, and any caveats about
    image quality or distribution shift.

    Args:
        image_path: Path to a 2-D MRI slice (PNG, JPEG, BMP, TIFF or WebP).
    """
    arguments = {"image_path": image_path}
    path = Path(image_path).expanduser()
    if not path.is_file():
        return _error("screen_brain_mri", arguments, f"no such image file: {path}")
    if path.suffix.lower() not in brain_data.IMAGE_SUFFIXES:
        return _error(
            "screen_brain_mri",
            arguments,
            f"unsupported image type '{path.suffix}'; expected one of "
            f"{sorted(brain_data.IMAGE_SUFFIXES)}",
        )

    detector = registry.get_brain_detector()
    try:
        prediction = detector.predict_image(path)
    except Exception as exc:  # decoding failures surface as tool errors, not crashes
        return _error("screen_brain_mri", arguments, f"could not read the image: {exc}")

    payload = prediction.as_dict()
    payload["image_path"] = str(path)
    return _record("screen_brain_mri", arguments, payload)


@beta_tool
def list_mri_slices(directory: str, limit: int = 25) -> str:
    """List MRI slice files available for review in a directory (recursively).

    Args:
        directory: Directory to scan.
        limit: Maximum number of paths to return (1-200).
    """
    arguments = {"directory": directory, "limit": limit}
    root = Path(directory).expanduser()
    if not root.is_dir():
        return _error("list_mri_slices", arguments, f"not a directory: {root}")

    limit = max(1, min(int(limit), 200))
    paths = sorted(
        str(p) for p in root.rglob("*") if p.suffix.lower() in brain_data.IMAGE_SUFFIXES
    )
    return _record(
        "list_mri_slices",
        arguments,
        {"directory": str(root), "total_found": len(paths), "paths": paths[:limit]},
    )


# --------------------------------------------------------------------------- #
# Provenance, reference, reporting
# --------------------------------------------------------------------------- #


@beta_tool
def describe_model(modality: str) -> str:
    """Return the model card for a detector: algorithm, training data, out-of-fold
    metrics, decision thresholds, known limitations, and whether it is fit to serve.

    Consult this before quoting any probability, so the answer states what the
    number is actually based on.

    Args:
        modality: "breast" or "brain".
    """
    arguments = {"modality": modality}
    key = str(modality).strip().lower()
    if key == "breast":
        detector = registry.get_breast_detector()
        payload = detector.card.as_dict()
        payload["feature_names"] = detector.feature_names
    elif key == "brain":
        detector = registry.get_brain_detector()
        payload = detector.card.as_dict()
        payload["feature_groups"] = [
            "global intensity", "texture", "left/right symmetry",
            "radial profile", "focal blob",
        ]
    else:
        return _error("describe_model", arguments, "modality must be 'breast' or 'brain'")

    payload["disclaimer"] = DISCLAIMER
    return _record("describe_model", arguments, payload)


@beta_tool
def lookup_reference(query: str) -> str:
    """Search Onco Agent's offline reference notes on imaging signs, workup
    pathways, model limitations and governance.

    General background only - it is not a guideline database and must not be
    cited as clinical authority.

    Args:
        query: Free-text query, e.g. "brain mass signs" or "breast triple assessment".
    """
    arguments = {"query": query}
    hits = knowledge.search(query)
    return _record(
        "lookup_reference",
        arguments,
        {"query": query, "notes": [{"topic": t, "text": x} for t, x in hits]},
    )


@beta_tool
def save_case_report(title: str, markdown_body: str) -> str:
    """Persist a case report to the Onco Agent reports directory.

    Call this once, at the end of a workup, with the finished narrative. The
    standard disclaimer and the tool-call audit trail are appended automatically
    - do not duplicate them in the body.

    Args:
        title: Short report title, e.g. "Case 12 - breast FNA screen".
        markdown_body: The report body in Markdown.
    """
    from onco_agent.reporting import write_report

    arguments = {"title": title, "markdown_body": f"<{len(markdown_body)} chars>"}
    try:
        path = write_report(title=title, body=markdown_body, calls=list(CALL_LOG))
    except OSError as exc:
        return _error("save_case_report", arguments, f"could not write report: {exc}")
    return _record(
        "save_case_report", arguments, {"saved_to": str(path), "title": title}
    )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

ALL_TOOLS = [
    screen_breast_case,
    get_breast_reference_case,
    list_breast_reference_cases,
    screen_brain_mri,
    list_mri_slices,
    describe_model,
    lookup_reference,
    save_case_report,
]


@dataclass
class ToolBox:
    """Convenience accessor used by the offline planner and the tests."""

    tools: list = field(default_factory=lambda: list(ALL_TOOLS))

    def call(self, name: str, **kwargs: Any) -> str:
        for tool in self.tools:
            if tool.name == name:
                return tool.call(kwargs)
        raise KeyError(f"unknown tool: {name}")


def reports_dir() -> Path:
    return PATHS.ensure().reports
