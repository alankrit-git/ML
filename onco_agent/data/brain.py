"""Brain-MRI training data.

Two sources, in priority order:

1. **A real corpus on disk.** Point ``--brain-data`` at a directory laid out as
   ``<root>/{tumor,no_tumor}/*.{png,jpg,...}`` (the layout used by the common
   public brain-MRI classification sets). Class directories may also be named
   ``yes``/``no``, or any of the aliases in ``CLASS_ALIASES``.

2. **Synthetic head phantoms.** When no corpus is supplied, Onco Agent
   generates axial-slice phantoms: an elliptical skull, textured parenchyma,
   symmetric ventricles, and — in the tumour class — a focal enhancing lesion
   with surrounding oedema and mass effect on the midline.

The phantoms exist so the whole agent is runnable and testable end to end with
no download. A model trained on them describes phantom geometry, not human
pathology, and every artifact produced from them is stamped ``synthetic``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from onco_agent.config import MRI_IMAGE_SIZE, RANDOM_STATE, SYNTHETIC_MRI_PER_CLASS

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

CLASS_ALIASES: dict[str, int] = {
    "tumor": 1,
    "tumour": 1,
    "yes": 1,
    "positive": 1,
    "glioma": 1,
    "meningioma": 1,
    "pituitary": 1,
    "no_tumor": 0,
    "no_tumour": 0,
    "notumor": 0,
    "no": 0,
    "negative": 0,
    "healthy": 0,
    "normal": 0,
}


@dataclass(frozen=True)
class BrainDataset:
    images: np.ndarray  # (n, H, W) float in [0, 1]
    y: np.ndarray  # 1 = tumour present, 0 = no tumour
    provenance: str
    synthetic: bool

    @property
    def n_samples(self) -> int:
        return int(self.images.shape[0])

    @property
    def prevalence(self) -> float:
        return float(self.y.mean())


# --------------------------------------------------------------------------- #
# Real corpus
# --------------------------------------------------------------------------- #


def load_image(path: str | Path, size: int = MRI_IMAGE_SIZE) -> np.ndarray:
    """Read one slice as a square, greyscale array scaled to [0, 1].

    Contrast normalisation deliberately does *not* happen here — it lives in
    :func:`onco_agent.ml.features.extract`, so that every path into the model
    (real image, synthetic phantom, in-memory array) is normalised exactly once
    and identically. Splitting it across the loaders is how train/serve skew
    gets in.
    """
    from PIL import Image  # imported lazily: keeps `--help` fast

    with Image.open(path) as handle:
        grey = handle.convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(grey, dtype=np.float64) / 255.0


def load_directory(root: str | Path, size: int = MRI_IMAGE_SIZE) -> BrainDataset:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"brain MRI dataset directory not found: {root}")

    images: list[np.ndarray] = []
    labels: list[int] = []
    seen_classes: set[str] = set()

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = CLASS_ALIASES.get(class_dir.name.strip().lower().replace(" ", "_"))
        if label is None:
            continue
        files = sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            continue
        seen_classes.add(class_dir.name)
        for path in files:
            images.append(load_image(path, size=size))
            labels.append(label)

    if len(set(labels)) < 2:
        raise ValueError(
            f"{root} must contain both a tumour and a non-tumour class directory "
            f"(recognised names: {', '.join(sorted(CLASS_ALIASES))}). "
            f"Found: {sorted(seen_classes) or 'none'}"
        )

    return BrainDataset(
        images=np.stack(images),
        y=np.asarray(labels, dtype=int),
        provenance=f"user corpus at {root} ({len(images)} slices, classes: "
        f"{', '.join(sorted(seen_classes))})",
        synthetic=False,
    )


# --------------------------------------------------------------------------- #
# Synthetic head phantoms
# --------------------------------------------------------------------------- #


def _ellipse_mask(
    grid_y: np.ndarray, grid_x: np.ndarray, cy: float, cx: float, ry: float, rx: float
) -> np.ndarray:
    return ((grid_y - cy) / ry) ** 2 + ((grid_x - cx) / rx) ** 2 <= 1.0


def _smooth(field: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(field, sigma=sigma)


def make_phantom(
    rng: np.random.Generator, tumour: bool, size: int = MRI_IMAGE_SIZE
) -> np.ndarray:
    """Render one synthetic axial head slice."""
    grid_y, grid_x = np.mgrid[0:size, 0:size].astype(float)
    centre = size / 2.0

    # Head position and shape vary a little between "patients".
    cy = centre + rng.normal(0, size * 0.015)
    cx = centre + rng.normal(0, size * 0.015)
    ry = size * rng.uniform(0.38, 0.44)
    rx = size * rng.uniform(0.32, 0.38)

    skull = _ellipse_mask(grid_y, grid_x, cy, cx, ry, rx)
    brain = _ellipse_mask(grid_y, grid_x, cy, cx, ry * 0.88, rx * 0.86)

    image = np.zeros((size, size))
    image[skull] = 0.82  # bright calvarium
    image[brain] = 0.44  # parenchyma

    # Grey/white differentiation: a slightly brighter cortical rim.
    cortex = brain & ~_ellipse_mask(grid_y, grid_x, cy, cx, ry * 0.70, rx * 0.68)
    image[cortex] += 0.10

    # Lateral ventricles - symmetric, hypointense.
    v_offset = rx * 0.20
    for sign in (-1, 1):
        ventricle = _ellipse_mask(
            grid_y, grid_x, cy - ry * 0.05, cx + sign * v_offset, ry * 0.20, rx * 0.09
        )
        image[ventricle] = 0.18

    # Parenchymal texture and acquisition noise.
    image += _smooth(rng.normal(0, 1.0, (size, size)), sigma=3.0) * 0.05 * brain
    image += rng.normal(0, 0.012, (size, size))

    if tumour:
        # Focal lesion, off midline, with peritumoural oedema and mass effect.
        angle = rng.uniform(0, 2 * np.pi)
        radial = rng.uniform(0.25, 0.60)
        ly = cy + np.sin(angle) * ry * radial
        lx = cx + np.cos(angle) * rx * radial
        lesion_r = size * rng.uniform(0.055, 0.115)
        aspect = rng.uniform(0.7, 1.4)

        lesion = _ellipse_mask(grid_y, grid_x, ly, lx, lesion_r, lesion_r * aspect)
        oedema = _ellipse_mask(
            grid_y, grid_x, ly, lx, lesion_r * 1.9, lesion_r * aspect * 1.9
        )
        # Enhancing (bright) or necrotic/cystic (dark) - both occur in practice.
        enhancing = rng.random() < 0.72
        core = 0.44 + (rng.uniform(0.22, 0.38) if enhancing else -rng.uniform(0.18, 0.28))

        image[oedema & brain] += 0.06  # vasogenic oedema, mildly hyperintense
        image[lesion & brain] = core
        image[lesion & brain] += rng.normal(0, 0.035, int((lesion & brain).sum()))

        # Mass effect: shift a thin midline strip away from the lesion.
        shift = int(np.sign(lx - cx) * -1 * rng.integers(1, 4))
        strip = slice(int(cx) - 2, int(cx) + 3)
        if shift:
            image[:, strip] = np.roll(image[:, strip], shift, axis=0)

    return _apply_acquisition_nuisance(image, rng)


def _apply_acquisition_nuisance(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add the variation any real acquisition carries: patient positioning, a
    smooth coil bias field, per-study gain and gamma, and sensor noise.

    Without this the phantoms are separable to arbitrary precision, and a
    boosted ensemble happily places a decision boundary thinner than one
    greyscale level - which then flips when the same image is saved and
    reloaded. The nuisance terms push the boundary into a low-density region
    where it belongs.
    """
    from scipy.ndimage import rotate

    size = image.shape[0]

    # Patient positioning: small in-plane rotation and translation.
    angle = rng.normal(0, 5.0)
    image = rotate(image, angle, reshape=False, order=1, mode="constant", cval=0.0)
    image = np.roll(image, int(rng.integers(-3, 4)), axis=0)
    image = np.roll(image, int(rng.integers(-3, 4)), axis=1)

    # Receive-coil bias field: a smooth low-order multiplicative gradient.
    grid_y, grid_x = np.mgrid[0:size, 0:size].astype(float) / size
    bias = (
        1.0
        + rng.uniform(-0.18, 0.18) * (grid_y - 0.5)
        + rng.uniform(-0.18, 0.18) * (grid_x - 0.5)
    )
    image = image * bias

    # Per-study gain and gamma, then sensor noise.
    image = np.clip(image, 0.0, 1.0) ** rng.uniform(0.85, 1.20)
    image = image * rng.uniform(0.88, 1.10)
    image = image + rng.normal(0, rng.uniform(0.008, 0.030), image.shape)

    return np.clip(image, 0.0, 1.0)


def quantise(image: np.ndarray) -> np.ndarray:
    """Round-trip through 8-bit storage.

    Synthetic phantoms are generated as float arrays, but every real slice
    reaches the model via an 8-bit image file. Training on un-quantised floats
    lets the classifier settle on decision boundaries finer than one greyscale
    level, which then flip on a saved-and-reloaded copy of the same image.
    """
    return np.round(np.clip(image, 0.0, 1.0) * 255.0) / 255.0


def make_synthetic_dataset(
    per_class: int = SYNTHETIC_MRI_PER_CLASS,
    size: int = MRI_IMAGE_SIZE,
    seed: int = RANDOM_STATE,
) -> BrainDataset:
    rng = np.random.default_rng(seed)
    images = [quantise(make_phantom(rng, tumour=False, size=size)) for _ in range(per_class)]
    images += [quantise(make_phantom(rng, tumour=True, size=size)) for _ in range(per_class)]
    labels = np.array([0] * per_class + [1] * per_class, dtype=int)
    return BrainDataset(
        images=np.stack(images),
        y=labels,
        provenance=(
            f"SYNTHETIC head phantoms ({per_class} per class, seed {seed}). "
            "Geometric simulation only - contains no human imaging and no "
            "clinically meaningful pathology."
        ),
        synthetic=True,
    )


def load_dataset(root: str | Path | None = None) -> BrainDataset:
    """Load a real corpus if one is given, otherwise fall back to phantoms."""
    if root is not None:
        return load_directory(root)
    return make_synthetic_dataset()
