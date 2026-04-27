"""
PyTorch Dataset for paper-03 mammography cohorts.

Supports CBIS-DDSM, CMMD, and RSNA Screening 2023. Each row in the CSV
manifest carries a path (DICOM or cached numpy), a binary cancer label,
a BI-RADS density bin in {0, 1, 2, 3} (mapped from 1..4), a patient_id,
and a dataset tag.

Two modes for I/O:
  - 'dicom': reads .dcm via preprocessing.preprocess_dicom on the fly.
  - 'cached_npy': loads pre-saved float32 numpy arrays of shape
    (target_size, target_size) or (target_size, target_size, 3). Faster
    when running ablations across many seeds.

Returns dict per sample:
  {
    'image': torch.float32 tensor (3, H, W),
    'label': torch.long scalar in {0, 1},  (0 = benign, 1 = malignant)
    'density': torch.long scalar in {0, 1, 2, 3} (-1 if missing),
    'patient_id': str,
    'dataset': str ('cbis-ddsm' | 'cmmd' | 'rsna'),
  }

CBIS-DDSM convention notes
--------------------------
  - BENIGN_WITHOUT_CALLBACK collapses to BENIGN -> label 0.
  - MALIGNANT -> label 1.
  - 'breast_density' field is BI-RADS 1..4; we shift to 0..3.

CMMD convention notes
---------------------
  - No native density labels. The CSV is expected to carry a derived
    density bin column (filled in by the auxiliary classifier from
    methods_v1.md section 3.5). Rows without density use -1, which
    callers must filter out before density-aware loss training.

RSNA convention notes
---------------------
  - 'cancer' column is the binary label.
  - 'density' is letter A..D; we map A->0, B->1, C->2, D->3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


_DATASETS = {"cbis-ddsm", "cmmd", "rsna"}
_LETTER_TO_BIN = {"A": 0, "B": 1, "C": 2, "D": 3}


def _normalize_label_cbis(pathology: str) -> int:
    """Map CBIS-DDSM pathology string to binary label.

    BENIGN and BENIGN_WITHOUT_CALLBACK collapse to 0; MALIGNANT -> 1.
    """
    s = str(pathology).strip().upper()
    if "MALIGNANT" in s:
        return 1
    return 0


def _normalize_density_value(value) -> int:
    """Map a density entry to bin in {0, 1, 2, 3} or -1 if missing/unknown.

    Accepts ints (1..4 BI-RADS or 0..3 zero-indexed), letters A..D,
    and NaN. Anything outside these returns -1.
    """
    if value is None:
        return -1
    if isinstance(value, float) and np.isnan(value):
        return -1
    if isinstance(value, (int, np.integer)):
        v = int(value)
        if 1 <= v <= 4:
            return v - 1
        if 0 <= v <= 3:
            return v
        return -1
    if isinstance(value, str):
        s = value.strip().upper()
        if s in _LETTER_TO_BIN:
            return _LETTER_TO_BIN[s]
        if s.isdigit():
            v = int(s)
            if 1 <= v <= 4:
                return v - 1
            if 0 <= v <= 3:
                return v
        return -1
    return -1


def normalize_manifest(
    df: pd.DataFrame,
    dataset: str,
) -> pd.DataFrame:
    """Coerce a per-dataset manifest into the common schema used here.

    Required output columns: ['path', 'label', 'density', 'patient_id', 'dataset'].
    Path is left as-is; it can point to a DICOM or a cached .npy.
    """
    if dataset not in _DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {_DATASETS}")
    out = pd.DataFrame()

    if dataset == "cbis-ddsm":
        path_col = next(
            (c for c in ("image_path", "image file path", "path") if c in df.columns),
            None,
        )
        if path_col is None:
            raise KeyError("CBIS-DDSM manifest needs an image path column")
        out["path"] = df[path_col].astype(str)
        out["label"] = df["pathology"].apply(_normalize_label_cbis).astype(int)
        density_col = next(
            (c for c in ("breast_density", "breast density") if c in df.columns),
            None,
        )
        if density_col is None:
            out["density"] = -1
        else:
            out["density"] = df[density_col].apply(_normalize_density_value).astype(int)
        out["patient_id"] = df["patient_id"].astype(str)

    elif dataset == "cmmd":
        path_col = next(
            (c for c in ("image_path", "path", "file_path") if c in df.columns),
            None,
        )
        if path_col is None:
            raise KeyError("CMMD manifest needs a path column")
        out["path"] = df[path_col].astype(str)
        # CMMD label sits under 'classification' (Benign/Malignant) or 'label'.
        if "classification" in df.columns:
            out["label"] = (
                df["classification"].astype(str).str.upper().str.contains("MALIG").astype(int)
            )
        elif "label" in df.columns:
            out["label"] = df["label"].astype(int)
        else:
            raise KeyError("CMMD manifest needs 'classification' or 'label'")
        density_col = next(
            (c for c in ("density_pred", "density", "breast_density") if c in df.columns),
            None,
        )
        if density_col is None:
            out["density"] = -1
        else:
            out["density"] = df[density_col].apply(_normalize_density_value).astype(int)
        pid_col = "ID1" if "ID1" in df.columns else "patient_id"
        out["patient_id"] = df[pid_col].astype(str)

    else:  # rsna
        path_col = next(
            (c for c in ("image_path", "path", "file_path") if c in df.columns),
            None,
        )
        if path_col is None:
            raise KeyError("RSNA manifest needs a path column")
        out["path"] = df[path_col].astype(str)
        if "cancer" in df.columns:
            out["label"] = df["cancer"].astype(int)
        elif "label" in df.columns:
            out["label"] = df["label"].astype(int)
        else:
            raise KeyError("RSNA manifest needs 'cancer' or 'label'")
        if "density" in df.columns:
            out["density"] = df["density"].apply(_normalize_density_value).astype(int)
        else:
            out["density"] = -1
        pid_col = "patient_id" if "patient_id" in df.columns else "PatientID"
        out["patient_id"] = df[pid_col].astype(str)

    out["dataset"] = dataset
    out = out.reset_index(drop=True)
    return out


class MammographyDataset(Dataset):
    """Unified mammography dataset for paper-03.

    Args:
        manifest: pandas DataFrame OR path to a CSV with columns
            recognized by `normalize_manifest`. May contain rows from a
            single dataset or from multiple cohorts already normalized.
        image_dir: optional root prefix prepended to relative paths.
        target_size: 518 for Mammo-CLIP, 1024 otherwise.
        mode: 'dicom' (preprocess on the fly) or 'cached_npy' (load .npy).
        clahe: apply CLAHE during DICOM preprocessing (ignored in npy mode).
        transform: optional callable applied after loading. Receives a
            (3, H, W) float32 torch tensor and returns the same shape.
        dataset: when manifest is a per-cohort DataFrame without a 'dataset'
            column, the cohort name to attach via normalize_manifest.
        require_density: drop rows where density == -1. Use this when the
            density-aware loss is on.

    Returns dict per __getitem__ (see module docstring).
    """

    def __init__(
        self,
        manifest: Union[str, Path, pd.DataFrame],
        image_dir: Optional[Union[str, Path]] = None,
        target_size: int = 1024,
        mode: str = "dicom",
        clahe: bool = False,
        transform: Optional[Callable] = None,
        dataset: Optional[str] = None,
        require_density: bool = False,
    ):
        if mode not in {"dicom", "cached_npy"}:
            raise ValueError(f"mode must be 'dicom' or 'cached_npy', got {mode!r}")
        if target_size not in {518, 1024}:
            # Allow other sizes but flag at construction.
            print(f"[MammographyDataset] note: non-standard target_size={target_size}")

        if isinstance(manifest, (str, Path)):
            df = pd.read_csv(manifest)
        else:
            df = manifest.copy()

        if "dataset" not in df.columns:
            if dataset is None:
                raise ValueError(
                    "manifest has no 'dataset' column; pass dataset=cbis-ddsm/cmmd/rsna"
                )
            df = normalize_manifest(df, dataset=dataset)
        else:
            required = {"path", "label", "density", "patient_id", "dataset"}
            missing = required - set(df.columns)
            if missing:
                raise KeyError(f"normalized manifest missing columns: {missing}")

        if require_density:
            before = len(df)
            df = df[df["density"] >= 0].reset_index(drop=True)
            dropped = before - len(df)
            if dropped > 0:
                print(f"[MammographyDataset] dropped {dropped} rows with no density")

        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir) if image_dir is not None else None
        self.target_size = target_size
        self.mode = mode
        self.clahe = clahe
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        if self.image_dir is not None and not p.is_absolute():
            p = self.image_dir / p
        return p

    def _load_dicom(self, path: Path) -> np.ndarray:
        # Lazy import so the module imports cleanly without pydicom installed.
        from preprocessing import preprocess_dicom

        return preprocess_dicom(
            str(path),
            target_size=self.target_size,
            clahe=self.clahe,
            return_3channel=True,
        )

    def _load_npy(self, path: Path) -> np.ndarray:
        arr = np.load(str(path))
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            # CHW saved; convert to HWC
            arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        return arr

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        path = self._resolve_path(str(row["path"]))

        if self.mode == "dicom":
            img_hwc = self._load_dicom(path)
        else:
            img_hwc = self._load_npy(path)

        # Convert HWC float32 to CHW torch tensor.
        img = torch.from_numpy(np.ascontiguousarray(img_hwc)).permute(2, 0, 1).contiguous()
        if self.transform is not None:
            img = self.transform(img)

        density_raw = int(row["density"])
        density_tensor = torch.tensor(density_raw if density_raw >= 0 else -1, dtype=torch.long)

        return {
            "image": img.float(),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "density": density_tensor,
            "patient_id": str(row["patient_id"]),
            "dataset": str(row["dataset"]),
        }


def collate_mammography(batch: list) -> dict:
    """Collate function that stacks tensors and keeps strings as lists."""
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "density": torch.stack([b["density"] for b in batch], dim=0),
        "patient_id": [b["patient_id"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
    }


# ---------------------------------------------------------------------------
# Smoke test (synthetic; avoids requiring real DICOMs)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    tmpdir = Path(tempfile.mkdtemp())
    n = 6
    paths = []
    for i in range(n):
        arr = np.random.rand(64, 64).astype(np.float32)
        p = tmpdir / f"sample_{i:03d}.npy"
        np.save(p, arr)
        paths.append(str(p))

    df = pd.DataFrame(
        {
            "path": paths,
            "label": [0, 1, 0, 1, 1, 0],
            "density": [0, 1, 2, 3, -1, 2],
            "patient_id": [f"P{i:03d}" for i in range(n)],
            "dataset": ["cbis-ddsm"] * n,
        }
    )

    ds = MammographyDataset(df, target_size=64, mode="cached_npy")
    print(f"len(dataset) = {len(ds)}")
    sample = ds[0]
    print(f"image shape  : {tuple(sample['image'].shape)} ({sample['image'].dtype})")
    print(f"label        : {sample['label'].item()}")
    print(f"density      : {sample['density'].item()}")
    print(f"patient_id   : {sample['patient_id']}")
    print(f"dataset      : {sample['dataset']}")

    from torch.utils.data import DataLoader

    dl = DataLoader(ds, batch_size=3, collate_fn=collate_mammography)
    batch = next(iter(dl))
    print(f"batch image  : {tuple(batch['image'].shape)}")
    print(f"batch label  : {batch['label'].tolist()}")
    print(f"batch density: {batch['density'].tolist()}")

    ds2 = MammographyDataset(df, target_size=64, mode="cached_npy", require_density=True)
    print(f"len with require_density=True = {len(ds2)}")
