"""A small offline reference the agent can consult.

Deliberately general background on how each modality is worked up, so the agent
frames its output in the right vocabulary and escalates to the right next step.
It is *not* a guideline database and carries no institutional authority -
anything that matters clinically must come from a current, local protocol.
"""

from __future__ import annotations

NOTES: dict[str, str] = {
    "breast_features": (
        "WDBC morphometry describes cell nuclei segmented from a fine-needle "
        "aspirate. Ten base measurements (radius, texture, perimeter, area, "
        "smoothness, compactness, concavity, concave points, symmetry, fractal "
        "dimension) are each reported three ways: mean across nuclei, standard "
        "error, and 'worst' (mean of the three largest values). The 'worst' "
        "family carries most of the discriminative signal, because malignancy "
        "shows up as a minority population of grossly abnormal nuclei rather "
        "than a uniform shift. Concave points and perimeter/area dominate: "
        "irregular, indented nuclear contours are a classic malignant feature."
    ),
    "breast_workup": (
        "A suspicious result on aspirate morphometry sits inside triple "
        "assessment: clinical examination, imaging (mammography plus targeted "
        "ultrasound; MRI in dense breasts or for extent of disease), and tissue "
        "sampling. Core-needle biopsy, not FNA, is the usual definitive step "
        "because it preserves architecture and supports receptor testing. "
        "Discordance between any two legs of the triple assessment is itself an "
        "indication to escalate rather than to reassure."
    ),
    "breast_limits": (
        "Morphometric classifiers predict the malignancy of the sampled lesion "
        "only. They cannot detect a sampling error (a needle that missed the "
        "lesion yields benign-looking nuclei), and they say nothing about "
        "grade, stage, receptor status or multifocality."
    ),
    "brain_signs": (
        "On an axial slice, the signs that most often indicate a mass are: loss "
        "of left/right symmetry; a focal region whose intensity differs from "
        "surrounding parenchyma (enhancing/bright, or necrotic/cystic/dark); "
        "surrounding vasogenic oedema as a less sharply bordered halo; and mass "
        "effect - effacement of sulci or ventricles and midline shift. Onco "
        "Agent's MRI features are engineered to proxy exactly these."
    ),
    "brain_workup": (
        "A suspected intracranial mass is characterised with multi-sequence MRI "
        "(T1 pre- and post-gadolinium, T2, FLAIR, diffusion), not a single "
        "slice. Differential diagnosis for a ring-enhancing lesion includes "
        "abscess, metastasis, high-grade glioma, demyelination, subacute "
        "infarct and post-surgical change - a two-class tumour/no-tumour "
        "classifier cannot separate these. Confirmed masses go to a "
        "neurosurgical and neuro-oncology multidisciplinary review."
    ),
    "brain_limits": (
        "Single-slice, single-sequence classification is a screening aid at "
        "best. A lesion outside the supplied slice is invisible; a rotated, "
        "sagittal or cropped image silently breaks the symmetry features; and "
        "intensity is not calibrated between scanners, so contrast normalisation "
        "is doing a lot of work."
    ),
    "calibration": (
        "Onco Agent reports a calibrated probability and a triage band, not a "
        "diagnosis. The band between the rule-out and rule-in thresholds is "
        "deliberately wide: in the equivocal zone the correct output is 'I "
        "decline to call this - escalate', not a confident guess. Reported "
        "metrics are out-of-fold cross-validated, never in-sample."
    ),
    "governance": (
        "Onco Agent is a research prototype, not a regulated medical device. It "
        "is not cleared or CE-marked, has had no prospective validation, and no "
        "output may be used to make or defer a clinical decision. Every result "
        "requires review by a qualified clinician who has the full record."
    ),
}


#: Words too common to carry signal. Without this the longest note wins every
#: query simply by containing "the" the most times.
STOPWORDS = frozenset(
    """
    the and for with from that this than then they them there these those into
    over under about above below out off not but are was were has have had its
    it's you your our their his her can could would should may might must will
    all any some each other more most such only own same too very just also
    please give show tell find look review check run about what which who whom
    when where why how does did done use used using
    """.split()
)


def _tokenise(text: str) -> list[str]:
    cleaned = "".join(c if c.isalnum() else " " for c in text.lower())
    return [t for t in cleaned.split() if len(t) > 2 and t not in STOPWORDS and not t.isdigit()]


def search(query: str, limit: int = 3) -> list[tuple[str, str]]:
    """Rank notes by term overlap, length-normalised. Small corpus, simple scorer."""
    terms = set(_tokenise(query))
    if not terms:
        return list(NOTES.items())[:limit]

    scored: list[tuple[float, str, str]] = []
    for topic, text in NOTES.items():
        tokens = _tokenise(f"{topic} {text}")
        if not tokens:
            continue
        # Normalise by note length so a long note cannot win on bulk alone.
        overlap = sum(tokens.count(term) for term in terms) / (len(tokens) ** 0.5)
        # A hit in the topic name is a much stronger signal than one in the body.
        overlap += 2.0 * sum(term in topic.split("_") for term in terms)
        if overlap:
            scored.append((overlap, topic, text))

    if not scored:
        return [("governance", NOTES["governance"])]
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [(topic, text) for _, topic, text in scored[:limit]]
