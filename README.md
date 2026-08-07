# Onco Agent

An agentic AI application in Python for **breast cancer** and **brain tumour**
detection support. Two machine-learning detectors sit behind a Claude-driven
agent loop that plans the workup, calls the detectors as tools, checks their
provenance, and writes a structured case report with a full audit trail.

> ## ⚠️ Not for clinical use
>
> Onco Agent is a research and educational prototype. It is **not a medical
> device**, is not cleared or CE-marked, has had no prospective validation, and
> must not be used to diagnose, treat or triage any patient. Every output
> requires review by a qualified clinician. The bundled brain-MRI model ships
> trained on **synthetic phantoms** and has never seen a human brain.

---

## What it does

| Modality | Input | Model | Out-of-fold ROC-AUC |
| --- | --- | --- | --- |
| Breast | 30 WDBC nuclear-morphometry features from a fine-needle aspirate | Standardised L2 logistic regression | **0.995** (569 real cases) |
| Brain | One 2-D MRI slice (PNG/JPEG/…) | 63 named image descriptors → gradient-boosted trees | **1.000** (480 synthetic phantoms) |

Both detectors return a calibrated probability, a **triage band**, the features
that drove the result, and any data-quality caveats — never a diagnosis.

```
p < 0.15          negative        routine surveillance
0.15 ≤ p < 0.70   indeterminate   the model declines to call it → escalate
p ≥ 0.70          positive        expedite the modality-specific workup
```

The indeterminate band is deliberately wide. In screening, an honest "escalate
this to a human" is worth more than a confident coin flip.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
```

Optional, for the Claude-driven agent: `export ANTHROPIC_API_KEY=sk-ant-...`
(or run `ant auth login`). Without credentials everything still works — the
agent falls back to a deterministic planner that drives the same tools.

## Quick start

```bash
onco-agent demo                                    # end-to-end smoke run
onco-agent train                                   # train + persist both detectors
onco-agent screen breast --case 12                 # score a real WDBC case
onco-agent screen brain --image slice.png          # score an MRI slice
onco-agent model-card                              # provenance, metrics, limitations
onco-agent ask "work up breast case 12"            # agentic workup
onco-agent chat                                    # interactive session
```

Artifacts (models, reports, generated slices) land in `./artifacts`, or wherever
`ONCO_AGENT_HOME` points.

### Example

```
$ onco-agent screen breast --case 12

Onco Agent v0.1.0 - breast FNA screen (WDBC reference case 12)

  Probability of malignancy: 1.000
  Triage band:              POSITIVE
  Next step:                Features are suggestive of malignancy. Expedite
                            diagnostic mammography with targeted ultrasound
                            and, if discordant, core-needle biopsy.

  Drivers:
    perimeter_se     value=11.07     z= +4.06  push= +1.98
    compactness_se   value=0.08297   z= +3.21  push= +1.42
    ...

  ! Out-of-distribution input: texture_se, perimeter_se, concave_points_se sit
    more than 4 SD from the training mean. The probability is an extrapolation.
```

## Architecture

```
                 ┌──────────────────────────────────────────┐
   prompt ──────▶│  OncoAgent  (Claude Opus 5, tool runner) │
                 │  ↳ deterministic planner when offline    │
                 └───────────────────┬──────────────────────┘
                                     │ tool calls (audited)
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
  screen_breast_case          screen_brain_mri              describe_model
  get_breast_reference_case   list_mri_slices               lookup_reference
  list_breast_reference_cases                               save_case_report
        │                            │                            │
        ▼                            ▼                            ▼
  BreastDetector               BrainDetector                 ModelCard
  (WDBC morphometry)           (MRI features → GBT)          (metrics, limits)
```

* `onco_agent/data/` — dataset loaders: WDBC via scikit-learn; MRI from an image
  folder, or synthetic head phantoms.
* `onco_agent/ml/` — feature extraction, the two detectors, honest out-of-fold
  evaluation, and a load-or-train registry.
* `onco_agent/agent/` — the tool surface, the system prompt, the Claude loop,
  the offline planner and the reference notes.
* `onco_agent/reporting.py` — case reports, always stamped with the disclaimer
  and the tool-call audit trail.

### The agent loop

Built on the Anthropic SDK's tool runner (`client.beta.messages.tool_runner`),
which owns the request → `tool_use` → execute → feed-back cycle. Onco Agent
iterates it rather than calling `until_done()`, so every assistant turn is
recorded as it happens. The loop runs `claude-opus-5` with adaptive thinking and
server-side refusal fallbacks; `stop_reason` is checked before any content is
read, so a safety refusal can never be mistaken for a finished assessment.

### Brain MRI features

No CNN — instead ~63 named descriptors, grouped by the radiologic sign each one
proxies, so the agent can explain *why* a slice scored the way it did:

* **global intensity** — histogram shape, entropy, tail mass
* **texture** — gradient/Laplacian energy, grey-level co-occurrence summary
* **symmetry** — left/right mirror difference, per-quadrant imbalance
* **radial profile** — mean intensity per concentric ring
* **focal blob** — area, compactness, eccentricity, contrast and off-centre
  distance of the largest hyper-/hypo-intense region inside the brain

On the phantoms the top-ranked drivers come out as `hyper_blob_contrast`,
`quadrant_spread` and `hyper_blob_offcentre` — a bright focal lesion, off
midline, breaking hemispheric symmetry. Exactly the signs the features encode.

## Training the brain model on real data

The bundled brain model is trained on synthetic phantoms and is **clinically
meaningless**. To train on a real corpus, lay it out as:

```
mri_root/
  tumor/     img001.png  img002.png  ...
  no_tumor/  img101.png  img102.png  ...
```

(`yes`/`no`, `glioma`/`normal` and other aliases are also recognised.) Then:

```bash
onco-agent train --modality brain --brain-data /path/to/mri_root
```

The synthetic warning disappears from the model card and from every prediction
once the model is retrained on real images.

## Design notes

**Honest metrics.** Model cards report out-of-fold cross-validated metrics only.
A detector whose ROC-AUC falls below the serving floor keeps working but stamps
every prediction as unvalidated.

**Caveats travel with the number.** Out-of-distribution inputs, blank slices and
synthetic training data are attached to the prediction itself, not left in a
footnote — so they survive into the agent's answer and the written report.

**One normalisation, one place.** MRI contrast stretching happens inside feature
extraction and nowhere else. An earlier version normalised in the image loader
but trained on raw arrays; a healthy phantom scored 1.000. There is a regression
test pinning array and on-disk predictions together.

**Realistic simulation beats a clean one.** The phantom generator applies
rotation, a coil bias field, per-study gain/gamma, noise and 8-bit quantisation.
Without them the classes were separable to arbitrary precision and the ensemble
placed decision boundaries thinner than one greyscale level — which flipped when
the same image was saved and reloaded.

## Tests

```bash
python -m pytest tests -q     # 60 tests, ~15s, no network required
```

The Claude path is covered with a stub client, so the suite runs offline.

## Licence

MIT.
