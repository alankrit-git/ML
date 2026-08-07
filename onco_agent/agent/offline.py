"""Deterministic planner used when Claude is unavailable.

It parses the request for intent (which modality, which case, which image),
drives the same tools in the same order the system prompt asks Claude to use,
and renders a templated write-up. The detector output is byte-identical to a
Claude-driven run; only the narrative is mechanical.

This also gives the test suite a way to exercise the whole tool surface without
network access.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from onco_agent.agent import tools as agent_tools
from onco_agent.data import brain as brain_data

_IMAGE_PATTERN = re.compile(r"[\w./~\\-]+\.(?:png|jpe?g|bmp|tiff?|webp)", re.IGNORECASE)
_INDEX_PATTERN = re.compile(r"\b(?:case|index|row|id)\s*#?\s*(\d{1,3})\b", re.IGNORECASE)
_BARE_NUMBER = re.compile(r"\b(\d{1,3})\b")

_BREAST_TERMS = ("breast", "mammo", "fna", "aspirate", "wdbc", "nucle", "mastect")
_BRAIN_TERMS = ("brain", "mri", "tumour", "tumor", "glioma", "intracranial", "slice", "head")


def _detect_modalities(prompt: str) -> list[str]:
    lowered = prompt.lower()
    modalities = []
    if any(term in lowered for term in _BREAST_TERMS):
        modalities.append("breast")
    if any(term in lowered for term in _BRAIN_TERMS) and not _looks_breast_only(lowered):
        modalities.append("brain")
    return modalities or ["breast", "brain"]


def _looks_breast_only(lowered: str) -> bool:
    # "breast tumour" should not drag in the brain detector.
    brain_hits = [t for t in _BRAIN_TERMS if t in lowered]
    return brain_hits != [] and all(t in ("tumour", "tumor") for t in brain_hits)


def _find_case_index(prompt: str) -> int | None:
    match = _INDEX_PATTERN.search(prompt)
    if match:
        return int(match.group(1))
    if "case" in prompt.lower() or "index" in prompt.lower():
        bare = _BARE_NUMBER.search(prompt)
        if bare:
            return int(bare.group(1))
    return None


def _find_images(prompt: str) -> list[str]:
    found: list[str] = []
    for token in _IMAGE_PATTERN.findall(prompt):
        path = Path(token).expanduser()
        if path.is_file():
            found.append(str(path))
    if found:
        return found

    # A bare directory was named instead of a file.
    for token in prompt.split():
        candidate = Path(token.strip("'\"`,;")).expanduser()
        if candidate.is_dir():
            listing = json.loads(agent_tools.list_mri_slices.call({"directory": str(candidate)}))
            return list(listing.get("paths", []))[:5]
    return []


def _first_image_under(root: Path) -> list[str]:
    return [
        str(p) for p in sorted(root.rglob("*")) if p.suffix.lower() in brain_data.IMAGE_SUFFIXES
    ][:1]


def _render_prediction(payload: dict) -> str:
    if "error" in payload:
        return f"- Detector error: {payload['error']}"

    drivers = "; ".join(
        f"{c['name']} = {c['value']:.4g} (z = {c['z_score']:+.2f})"
        for c in payload.get("top_contributions", [])[:4]
    )
    lines = [
        f"- **Probability of {'malignancy' if payload['modality'] == 'breast' else 'tumour'}:** "
        f"{payload['probability']:.3f}",
        f"- **Triage band:** {payload['band'].upper()}",
        f"- **Recommended next step:** {payload['recommendation']}",
    ]
    if drivers:
        lines.append(f"- **Main drivers:** {drivers}")
    for caveat in payload.get("caveats", []):
        lines.append(f"- **Caveat:** {caveat}")
    return "\n".join(lines)


def run_offline(prompt: str):
    from onco_agent.agent.core import AgentRun

    sections: list[str] = []
    notes: list[str] = []
    modalities = _detect_modalities(prompt)

    # ------------------------------------------------------------- breast -- #
    if "breast" in modalities:
        card = json.loads(agent_tools.describe_model.call({"modality": "breast"}))
        index = _find_case_index(prompt)
        if index is None:
            listing = json.loads(
                agent_tools.list_breast_reference_cases.call({"label": "malignant", "limit": 1})
            )
            index = (listing.get("case_indices") or [0])[0]
            notes.append(
                f"No case index given; used reference case {index} to demonstrate the "
                "breast pathway."
            )

        reference = json.loads(
            agent_tools.get_breast_reference_case.call({"case_index": index})
        )
        if "error" in reference:
            sections.append(f"## Breast\n\n- Could not load case {index}: {reference['error']}")
        else:
            result = json.loads(
                agent_tools.screen_breast_case.call(
                    {"features_json": json.dumps(reference["features"])}
                )
            )
            sections.append(
                f"## Breast FNA screen - reference case {index}\n\n"
                f"{_render_prediction(result)}\n"
                f"- **Recorded ground truth:** {reference['ground_truth']}\n"
                f"- **Detector provenance:** {card['algorithm']}; out-of-fold ROC-AUC "
                f"{card['metrics']['roc_auc']:.3f}, sensitivity "
                f"{card['metrics']['sensitivity']:.3f}, specificity "
                f"{card['metrics']['specificity']:.3f} over {card['n_samples']} cases."
            )

    # -------------------------------------------------------------- brain -- #
    if "brain" in modalities:
        card = json.loads(agent_tools.describe_model.call({"modality": "brain"}))
        images = _find_images(prompt)
        if not images:
            notes.append(
                "No readable MRI slice was named in the request, so no brain screen was run. "
                "Pass an image path, or a directory of slices, to exercise this pathway."
            )
            sections.append(
                "## Brain MRI screen\n\n- Not run: no MRI slice supplied.\n"
                f"- **Detector provenance:** {card['training_data']}"
            )
        else:
            rendered = []
            for image in images[:5]:
                result = json.loads(agent_tools.screen_brain_mri.call({"image_path": image}))
                rendered.append(f"### `{Path(image).name}`\n\n{_render_prediction(result)}")
            sections.append(
                "## Brain MRI screen\n\n"
                + "\n\n".join(rendered)
                + f"\n\n- **Detector provenance:** {card['algorithm']}; out-of-fold ROC-AUC "
                f"{card['metrics']['roc_auc']:.3f} over {card['n_samples']} slices. "
                f"Training data: {card['training_data']}"
            )
            if card.get("synthetic_training_data"):
                notes.append(
                    "The brain detector is trained on synthetic phantoms. Its output has no "
                    "clinical meaning until it is retrained on a real MRI corpus."
                )

    # ------------------------------------------------------------ context -- #
    # Query per modality rather than with the raw prompt: a prompt is mostly
    # filesystem paths and filler, which drowns out the topical terms.
    for modality in modalities:
        references = json.loads(
            agent_tools.lookup_reference.call({"query": f"{modality} {prompt}"})
        )
        if references.get("notes"):
            top = references["notes"][0]
            sections.append(f"## Background: {top['topic']}\n\n{top['text']}")

    narrative = "\n\n".join(sections) if sections else "No applicable detector for this request."

    return AgentRun(
        prompt=prompt,
        narrative=narrative,
        tool_calls=list(agent_tools.CALL_LOG),
        mode="offline",
        model="deterministic-planner",
        notes=notes,
    )
