"""
Preprocessing pipeline for paper-03 mammography datasets.

Handles:
  - DICOM read with proper modality LUT (CBIS-DDSM, CMMD, RSNA, INbreast)
  - Photometric interpretation correction (MONOCHROME1 inversion)
  - Percentile clipping + min-max normalization to [0, 1]
  - Breast region cropping (largest connected component above threshold)
  - Dual-resolution resize: 518 for Mammo-CLIP, 1024 for others
  - Optional CLAHE for contrast enhancement
  - Output: float32 tensor in NHWC or NCHW

Usage:
    from preprocessing import preprocess_dicom

    img_518 = preprocess_dicom("path/to/image.dcm", target_size=518, clahe=False)
    img_1024 = preprocess_dicom("path/to/image.dcm", target_size=1024, clahe=True)

Dependencies: pydicom, numpy, opencv-python (for resize + CLAHE), scikit-image (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np


def read_dicom(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read a DICOM file and return pixel array + metadata.

    Returns
    -------
    pixel_array : np.ndarray (H, W) or (H, W, C) for color (rare in mammography)
    meta : dict with keys: photometric, bits_stored, rescale_slope, rescale_intercept,
           window_center, window_width, manufacturer, view_position
    """
    import pydicom

    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)

    meta = {
        "photometric": getattr(ds, "PhotometricInterpretation", "MONOCHROME2"),
        "bits_stored": getattr(ds, "BitsStored", 16),
        "rescale_slope": float(getattr(ds, "RescaleSlope", 1.0)),
        "rescale_intercept": float(getattr(ds, "RescaleIntercept", 0.0)),
        "window_center": getattr(ds, "WindowCenter", None),
        "window_width": getattr(ds, "WindowWidth", None),
        "manufacturer": getattr(ds, "Manufacturer", "Unknown"),
        "view_position": getattr(ds, "ViewPosition", "Unknown"),
        "patient_orientation": getattr(ds, "PatientOrientation", None),
        "rows": ds.Rows,
        "cols": ds.Columns,
    }

    # Apply modality LUT if present (rescale slope/intercept)
    arr = arr * meta["rescale_slope"] + meta["rescale_intercept"]

    return arr, meta


def fix_photometric(arr: np.ndarray, meta: dict) -> np.ndarray:
    """Invert MONOCHROME1 to MONOCHROME2 convention (high values = bright tissue)."""
    if str(meta["photometric"]).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


def percentile_normalize(
    arr: np.ndarray,
    low: float = 0.5,
    high: float = 99.5,
) -> np.ndarray:
    """Clip to [low, high] percentiles and rescale to [0, 1] float32."""
    lo = np.percentile(arr, low)
    hi = np.percentile(arr, high)
    if hi <= lo:
        # Degenerate image, return zeros
        return np.zeros_like(arr, dtype=np.float32)
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo)
    return arr.astype(np.float32)


def crop_breast_region(
    arr: np.ndarray,
    threshold_quantile: float = 0.05,
    pad: int = 8,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop to bounding box of breast tissue (largest connected component above threshold).

    Returns
    -------
    cropped : np.ndarray
    bbox : (top, left, bottom, right) in original coordinates
    """
    import cv2

    # Threshold above background
    threshold = np.quantile(arr, threshold_quantile)
    binary = (arr > threshold).astype(np.uint8) * 255

    # Find largest connected component
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels < 2:
        # Fallback: return whole image
        h, w = arr.shape
        return arr, (0, 0, h, w)

    # stats columns: [LEFT, TOP, WIDTH, HEIGHT, AREA]; index 0 is background
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    left = int(stats[largest_idx, cv2.CC_STAT_LEFT])
    top = int(stats[largest_idx, cv2.CC_STAT_TOP])
    width = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
    height = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])

    h, w = arr.shape
    top = max(0, top - pad)
    left = max(0, left - pad)
    bottom = min(h, top + height + 2 * pad)
    right = min(w, left + width + 2 * pad)

    cropped = arr[top:bottom, left:right]
    return cropped, (top, left, bottom, right)


def resize_image(arr: np.ndarray, target_size: int) -> np.ndarray:
    """Resize to (target_size, target_size) preserving aspect via padding."""
    import cv2

    h, w = arr.shape
    scale = target_size / max(h, w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad to target_size x target_size, breast on the left side (mammography convention)
    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    pad_top = (target_size - new_h) // 2
    canvas[pad_top:pad_top + new_h, :new_w] = resized
    return canvas


def apply_clahe(arr: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Input expected in [0, 1] float32. Output in [0, 1] float32.
    """
    import cv2

    arr_uint8 = (arr * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    out = clahe.apply(arr_uint8).astype(np.float32) / 255.0
    return out


def preprocess_dicom(
    path: str | Path,
    target_size: int = 1024,
    clahe: bool = False,
    return_3channel: bool = True,
) -> np.ndarray:
    """Full preprocessing pipeline for a single DICOM mammogram.

    Parameters
    ----------
    path : str | Path
        Path to DICOM file.
    target_size : int
        Output spatial size (typically 518 for Mammo-CLIP, 1024 otherwise).
    clahe : bool
        Whether to apply CLAHE for contrast enhancement.
    return_3channel : bool
        If True, replicate single channel to 3 channels (RGB) for ImageNet-pretrained models.

    Returns
    -------
    img : np.ndarray
        Shape (target_size, target_size) if return_3channel=False,
        else (target_size, target_size, 3). Dtype float32 in [0, 1].
    """
    arr, meta = read_dicom(path)
    arr = fix_photometric(arr, meta)
    arr = percentile_normalize(arr, low=0.5, high=99.5)
    arr, _ = crop_breast_region(arr)
    arr = resize_image(arr, target_size)
    if clahe:
        arr = apply_clahe(arr)
    if return_3channel:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr


# ---------------------------------------------------------------------------
# Patient-level GroupKFold splitter for CBIS-DDSM
# ---------------------------------------------------------------------------

def build_cbis_ddsm_splits(
    csv_dir: str | Path,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """Build patient-disjoint GroupKFold splits for CBIS-DDSM.

    Loads all 4 description CSVs (mass+calc, train+test), combines, and splits
    by patient_id so no leakage between folds.

    Returns
    -------
    splits : dict with keys 'train_test_official' (1,566 patients) and
             'fold_0' through 'fold_4' (each: train_patients, val_patients).
    """
    import pandas as pd
    from sklearn.model_selection import GroupKFold

    csv_dir = Path(csv_dir)
    dfs = []
    for name in [
        "mass_case_description_train_set.csv",
        "mass_case_description_test_set.csv",
        "calc_case_description_train_set.csv",
        "calc_case_description_test_set.csv",
    ]:
        p = csv_dir / name
        df = pd.read_csv(p)
        # Normalize density column name across mass and calc CSVs
        for old in ["breast_density", "breast density"]:
            if old in df.columns and "breast_density" not in df.columns:
                df = df.rename(columns={old: "breast_density"})
        df["lesion_type"] = "mass" if "mass" in name else "calc"
        df["split_official"] = "train" if "train" in name else "test"
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)

    # Collapse BENIGN_WITHOUT_CALLBACK -> BENIGN for binary classification
    combined["pathology_binary"] = combined["pathology"].apply(
        lambda x: "BENIGN" if "BENIGN" in str(x).upper() else "MALIGNANT"
    )

    # Patient-level groups
    patients = combined["patient_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    gkf = GroupKFold(n_splits=n_folds)
    folds = {}
    # Generate folds at patient level
    patient_array = combined["patient_id"].values
    fold_iter = gkf.split(combined, groups=patient_array)
    for k, (train_idx, val_idx) in enumerate(fold_iter):
        train_patients = sorted(combined.iloc[train_idx]["patient_id"].unique().tolist())
        val_patients = sorted(combined.iloc[val_idx]["patient_id"].unique().tolist())
        folds[f"fold_{k}"] = {
            "train_patients": train_patients,
            "val_patients": val_patients,
        }

    splits = {
        "n_total_cases": len(combined),
        "n_unique_patients": int(combined["patient_id"].nunique()),
        "official_train_test": {
            "train_patients": sorted(
                combined[combined["split_official"] == "train"]["patient_id"].unique().tolist()
            ),
            "test_patients": sorted(
                combined[combined["split_official"] == "test"]["patient_id"].unique().tolist()
            ),
        },
        **folds,
    }
    return splits


# ---------------------------------------------------------------------------
# Quick sanity check (run as script)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    print("paper-03 preprocessing.py — quick sanity check")
    print(f"Python: {sys.version.split()[0]}")

    # Test imports
    try:
        import pydicom
        print(f"  pydicom: {pydicom.__version__}")
    except ImportError:
        print("  pydicom: NOT INSTALLED — run: pip install pydicom")

    try:
        import cv2
        print(f"  opencv: {cv2.__version__}")
    except ImportError:
        print("  opencv: NOT INSTALLED — run: pip install opencv-python")

    try:
        import sklearn
        print(f"  scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("  scikit-learn: NOT INSTALLED — run: pip install scikit-learn")

    print("\nReady to use:")
    print("  preprocess_dicom('image.dcm', target_size=518, clahe=False)")
    print("  build_cbis_ddsm_splits('paper-03/data/raw/cbis-ddsm/', n_folds=5)")
