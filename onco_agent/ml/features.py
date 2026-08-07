"""Hand-engineered MRI features.

A CNN would be the obvious choice for MRI classification, but it needs a GPU, a
large corpus, and it gives the agent nothing to reason about. This module
instead extracts ~50 named, interpretable descriptors, grouped by the radiologic
sign each one proxies:

* **Global intensity** - histogram shape, entropy, tail mass. Picks up the
  abnormal bright/dark population a lesion introduces.
* **Texture** - gradient and Laplacian energy, plus a grey-level co-occurrence
  summary. Lesions disrupt the smooth parenchymal texture.
* **Symmetry** - left/right mirror difference by region. The single most useful
  sign on an axial slice: healthy brains are near-symmetric, masses are not.
* **Radial profile** - mean intensity per concentric ring, separating skull,
  cortex and deep structures.
* **Focal blob** - connected-component statistics of the brightest and darkest
  suprathreshold regions: area, compactness, eccentricity, contrast against
  local background.

Every feature is named, so the agent can quote *why* a slice scored the way it
did rather than emitting a bare probability.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9

N_HISTOGRAM_BINS = 12
N_RADIAL_RINGS = 6


def normalise_contrast(image: np.ndarray) -> np.ndarray:
    """Per-slice 1-99 percentile contrast stretch.

    MRI intensities are not calibrated across scanners or sequences, so absolute
    greyscale is not comparable between studies. This is the *only* place the
    stretch is applied, and it is applied on every path into the model, so
    training and inference cannot drift apart. It is near-idempotent: running it
    on an already-stretched slice is a no-op.
    """
    image = np.asarray(image, dtype=np.float64)
    low, high = np.percentile(image, (1.0, 99.0))
    if high - low < 1e-6:
        return np.zeros_like(image)
    return np.clip((image - low) / (high - low), 0.0, 1.0)


def _sobel(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import sobel

    return sobel(image, axis=0), sobel(image, axis=1)


def _entropy(values: np.ndarray, bins: int = 32) -> float:
    hist, _ = np.histogram(values, bins=bins, range=(0.0, 1.0), density=False)
    probability = hist.astype(float) / max(hist.sum(), 1)
    probability = probability[probability > 0]
    return float(-(probability * np.log2(probability)).sum())


def _brain_mask(image: np.ndarray) -> np.ndarray:
    """Rough head mask: everything meaningfully above the background floor."""
    from scipy.ndimage import binary_closing, binary_fill_holes

    threshold = max(float(np.percentile(image, 55)) * 0.45, 0.06)
    mask = image > threshold
    mask = binary_closing(mask, structure=np.ones((5, 5)))
    filled = binary_fill_holes(mask)
    mask = mask if filled is None else filled
    if mask.sum() < image.size * 0.05:  # degenerate slice; fall back to all-pixels
        return np.ones_like(image, dtype=bool)
    return mask


def _interior_mask(mask: np.ndarray) -> np.ndarray:
    """Head mask minus a rim, so blob analysis sees parenchyma, not calvarium.

    The skull is the brightest structure on the slice, so an un-eroded mask
    makes the top-percentile "blob" a thin bright ring whose connected-component
    structure changes wildly with sub-greyscale-level noise. Eroding past it
    both stabilises the features and matches what we actually want to measure:
    a focal lesion inside the brain.
    """
    from scipy.ndimage import binary_erosion

    rim = max(3, int(round(min(mask.shape) * 0.06)))
    eroded = binary_erosion(mask, structure=np.ones((3, 3)), iterations=rim)
    return eroded if eroded.sum() > mask.size * 0.02 else mask


def _blob_features(image: np.ndarray, mask: np.ndarray, bright: bool) -> dict[str, float]:
    """Statistics of the largest hyper- (or hypo-) intense connected region."""
    from scipy.ndimage import label

    mask = _interior_mask(mask)
    inside = image[mask]
    if inside.size == 0:
        inside = image.ravel()
    prefix = "hyper" if bright else "hypo"

    if bright:
        threshold = float(np.percentile(inside, 92))
        candidate = (image >= threshold) & mask
    else:
        threshold = float(np.percentile(inside, 8))
        candidate = (image <= threshold) & mask

    labelled, count = label(candidate)
    if count == 0:
        return {
            f"{prefix}_blob_area": 0.0,
            f"{prefix}_blob_compactness": 0.0,
            f"{prefix}_blob_eccentricity": 0.0,
            f"{prefix}_blob_contrast": 0.0,
            f"{prefix}_blob_offcentre": 0.0,
            f"{prefix}_blob_count": 0.0,
        }

    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    largest = int(sizes.argmax())
    blob = labelled == largest
    area = float(blob.sum())

    ys, xs = np.nonzero(blob)
    cy, cx = ys.mean(), xs.mean()
    # Second moments -> eccentricity of the best-fit ellipse.
    cov = np.cov(np.stack([ys - cy, xs - cx])) if area > 2 else np.eye(2)
    eigenvalues = np.sort(np.abs(np.linalg.eigvalsh(np.atleast_2d(cov))))
    eccentricity = float(np.sqrt(1.0 - (eigenvalues[0] + EPS) / (eigenvalues[-1] + EPS)))

    # Perimeter via a 4-neighbour boundary count -> isoperimetric compactness.
    padded = np.pad(blob, 1)
    boundary = (
        padded[1:-1, 1:-1]
        & ~(
            padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    )
    perimeter = float(boundary.sum())
    compactness = float(4.0 * np.pi * area / (perimeter**2 + EPS))

    surround = mask & ~candidate
    background = float(image[surround].mean()) if surround.any() else float(inside.mean())
    contrast = float(image[blob].mean() - background)

    height, width = image.shape
    offcentre = float(
        np.hypot(cy - height / 2.0, cx - width / 2.0) / (np.hypot(height, width) / 2.0)
    )

    return {
        f"{prefix}_blob_area": area / float(mask.sum() + EPS),
        f"{prefix}_blob_compactness": min(compactness, 4.0),
        f"{prefix}_blob_eccentricity": eccentricity,
        f"{prefix}_blob_contrast": contrast,
        f"{prefix}_blob_offcentre": offcentre,
        f"{prefix}_blob_count": float(min(count, 50)),
    }


def _glcm_summary(image: np.ndarray, levels: int = 8) -> dict[str, float]:
    """Compact grey-level co-occurrence summary at a 1-pixel horizontal offset."""
    quantised = np.clip((image * levels).astype(int), 0, levels - 1)
    left, right = quantised[:, :-1].ravel(), quantised[:, 1:].ravel()
    glcm = np.zeros((levels, levels), dtype=float)
    np.add.at(glcm, (left, right), 1.0)
    glcm /= glcm.sum() + EPS
    glcm = (glcm + glcm.T) / 2.0

    i, j = np.indices(glcm.shape)
    diff = np.abs(i - j)
    contrast = float((glcm * diff**2).sum())
    homogeneity = float((glcm / (1.0 + diff**2)).sum())
    energy = float((glcm**2).sum())
    nonzero = glcm[glcm > 0]
    glcm_entropy = float(-(nonzero * np.log2(nonzero)).sum())
    return {
        "glcm_contrast": contrast,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_entropy": glcm_entropy,
    }


def extract(image: np.ndarray) -> dict[str, float]:
    """Map one normalised greyscale slice to a named feature dictionary."""
    if image.ndim != 2:
        raise ValueError(f"expected a 2-D greyscale slice, got shape {image.shape}")

    image = normalise_contrast(image)
    mask = _brain_mask(image)
    inside = image[mask]
    if inside.size == 0:
        inside = image.ravel()

    features: dict[str, float] = {}

    # --- Global intensity -------------------------------------------------- #
    features["intensity_mean"] = float(inside.mean())
    features["intensity_std"] = float(inside.std())
    centred = inside - inside.mean()
    scale = inside.std() + EPS
    features["intensity_skew"] = float((centred**3).mean() / scale**3)
    features["intensity_kurtosis"] = float((centred**4).mean() / scale**4)
    features["intensity_entropy"] = _entropy(inside)
    for label_, percentile in (("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95)):
        features[f"intensity_{label_}"] = float(np.percentile(inside, percentile))
    features["intensity_iqr"] = features["intensity_p75"] - features["intensity_p25"]
    features["bright_tail_fraction"] = float((inside > inside.mean() + 2 * inside.std()).mean())
    features["dark_tail_fraction"] = float((inside < inside.mean() - 2 * inside.std()).mean())
    features["head_area_fraction"] = float(mask.mean())

    histogram, _ = np.histogram(inside, bins=N_HISTOGRAM_BINS, range=(0.0, 1.0), density=False)
    histogram = histogram.astype(float) / (histogram.sum() + EPS)
    for index, value in enumerate(histogram):
        features[f"hist_bin_{index:02d}"] = float(value)

    # --- Texture ----------------------------------------------------------- #
    from scipy.ndimage import laplace

    gy, gx = _sobel(image)
    gradient = np.hypot(gy, gx)
    features["gradient_mean"] = float(gradient[mask].mean())
    features["gradient_std"] = float(gradient[mask].std())
    features["gradient_p95"] = float(np.percentile(gradient[mask], 95))
    features["edge_density"] = float((gradient[mask] > gradient[mask].mean()).mean())
    laplacian = laplace(image)
    features["laplacian_energy"] = float((laplacian[mask] ** 2).mean())
    features.update(_glcm_summary(image))

    # --- Symmetry ---------------------------------------------------------- #
    mirrored = image[:, ::-1]
    mirror_mask = mask & mask[:, ::-1]
    if mirror_mask.any():
        delta = np.abs(image - mirrored)[mirror_mask]
        features["symmetry_mad"] = float(delta.mean())
        features["symmetry_p95"] = float(np.percentile(delta, 95))
        features["symmetry_max"] = float(delta.max())
    else:
        features["symmetry_mad"] = features["symmetry_p95"] = features["symmetry_max"] = 0.0

    # Per-quadrant mean intensity, and the imbalance between hemispheres.
    height, width = image.shape
    quadrant_means: list[float] = []
    for row in (slice(0, height // 2), slice(height // 2, height)):
        for col in (slice(0, width // 2), slice(width // 2, width)):
            block = image[row, col]
            block_mask = mask[row, col]
            quadrant_means.append(float(block[block_mask].mean()) if block_mask.any() else 0.0)
    for index, value in enumerate(quadrant_means):
        features[f"quadrant_{index}_mean"] = value
    features["quadrant_spread"] = float(np.std(quadrant_means))
    left = image[:, : width // 2][mask[:, : width // 2]]
    right = image[:, width // 2 :][mask[:, width // 2 :]]
    features["hemisphere_mean_delta"] = float(
        abs((left.mean() if left.size else 0.0) - (right.mean() if right.size else 0.0))
    )
    features["hemisphere_std_delta"] = float(
        abs((left.std() if left.size else 0.0) - (right.std() if right.size else 0.0))
    )

    # --- Radial profile ---------------------------------------------------- #
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(float)
    radius = np.hypot(grid_y - height / 2.0, grid_x - width / 2.0)
    radius /= radius.max() + EPS
    edges = np.linspace(0.0, 1.0, N_RADIAL_RINGS + 1)
    for index in range(N_RADIAL_RINGS):
        ring = (radius >= edges[index]) & (radius < edges[index + 1]) & mask
        features[f"radial_ring_{index}_mean"] = float(image[ring].mean()) if ring.any() else 0.0

    # --- Focal blobs ------------------------------------------------------- #
    features.update(_blob_features(image, mask, bright=True))
    features.update(_blob_features(image, mask, bright=False))

    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)) for k, v in features.items()}


def feature_names() -> list[str]:
    """Stable, ordered feature names (derived from a probe extraction)."""
    probe = np.zeros((32, 32))
    probe[8:24, 8:24] = 0.5
    return list(extract(probe).keys())


def extract_batch(images: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Vectorise a stack of slices into a design matrix."""
    rows = [extract(image) for image in images]
    names = list(rows[0].keys())
    matrix = np.array([[row[name] for name in names] for row in rows], dtype=float)
    return matrix, names
