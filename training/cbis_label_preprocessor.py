"""CBIS-DDSM label preprocessor.

Combines the four CBIS-DDSM description CSVs (mass+calc, train+test) into a
unified parquet manifest with patient-level GroupKFold splits and a stable
mapping to DICOM file paths under `data/raw/cbis-ddsm/images/`.

Output:
    data/processed/cbis_unified.parquet   (one row per case)
    data/processed/cbis_splits.json       (5-fold patient-level splits)

This runs before any training so the dataloader can skip CSV parsing every
epoch. Idempotent: re-running rebuilds artifacts in place.

Usage:
    python cbis_label_preprocessor.py \
        --csv_dir /path/to/data/raw/cbis-ddsm/ \
        --image_dir /path/to/data/raw/cbis-ddsm/images/ \
        --out_dir /path/to/data/processed/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# CBIS-DDSM column names differ slightly between mass and calc CSVs. Normalize.
DENSITY_COLS = ("breast_density", "breast density")
CSV_NAMES = {
    "mass_train": "mass_case_description_train_set.csv",
    "mass_test": "mass_case_description_test_set.csv",
    "calc_train": "calc_case_description_train_set.csv",
    "calc_test": "calc_case_description_test_set.csv",
}


def _load_one_csv(csv_dir: Path, name: str) -> pd.DataFrame:
    """Load a single CBIS description CSV and normalize columns.

    Adds a `lesion_type` column (mass vs calc) and `split_official` (train vs
    test) so we can stratify or filter later.
    """
    fname = CSV_NAMES[name]
    df = pd.read_csv(csv_dir / fname)
    # Normalize density column name
    for old in DENSITY_COLS:
        if old in df.columns and "breast_density" not in df.columns:
            df = df.rename(columns={old: "breast_density"})
    df["lesion_type"] = "mass" if "mass" in name else "calc"
    df["split_official"] = "train" if "train" in name else "test"
    return df


def _binarize_pathology(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse BENIGN_WITHOUT_CALLBACK into BENIGN (binary classification).

    Adds:
      - `pathology_binary` ("BENIGN" / "MALIGNANT")
      - `label` (0 / 1)
    """
    df = df.copy()
    upper = df["pathology"].astype(str).str.upper()
    df["pathology_binary"] = np.where(upper.str.contains("MALIGNANT"), "MALIGNANT", "BENIGN")
    df["label"] = (df["pathology_binary"] == "MALIGNANT").astype(int)
    return df


def _density_bin(d) -> int:
    """Convert breast_density 1-4 to 0-indexed bin (D1=0 ... D4=3).

    Returns -1 if missing or invalid.
    """
    try:
        v = int(d)
        if 1 <= v <= 4:
            return v - 1
    except (TypeError, ValueError):
        pass
    return -1


def _resolve_image_path(image_dir: Path, image_file_path: str) -> Optional[str]:
    """Resolve a CBIS image_file_path field to an absolute path on disk.

    The CSVs store paths like
    `Mass-Training_P_00001_LEFT_CC/<study_uid>/<series_uid>/000000.dcm`. The
    NBIA Data Retriever lays them under `image_dir/<study_uid>/<series_uid>/...`
    when "Descriptive Directory Name" is selected. We try multiple strategies
    and return the first match. Returns None if no match (caller decides
    whether to skip or warn).
    """
    candidate = image_dir / image_file_path
    if candidate.exists():
        return str(candidate.resolve())
    # NBIA Descriptive Directory Name strips the top-level prefix and uses
    # `<modality>/<patient>/<study>/<series>/...`. Try the basename.
    basename = Path(image_file_path).name  # 000000.dcm
    for match in image_dir.rglob(basename):
        # Match if the parent series UID matches the path
        parts_target = image_file_path.split("/")
        parts_match = match.parts
        # Heuristic: any 2 trailing folder names match
        if len(parts_target) >= 2 and parts_target[-2] in parts_match:
            return str(match.resolve())
    return None


def build_unified_manifest(
    csv_dir: Path,
    image_dir: Path,
    resolve_paths: bool = False,
) -> pd.DataFrame:
    """Build the unified CBIS-DDSM manifest.

    Args:
        csv_dir: directory holding the four description CSVs.
        image_dir: directory under which NBIA wrote DICOM files. Only used
            when `resolve_paths=True`.
        resolve_paths: if True, attempt to resolve image_file_path to an
            absolute path on disk and add as `image_abs_path` column. Slow
            on first run (filesystem scan); skip during dev if data is not
            yet on disk.
    """
    frames = []
    for name in CSV_NAMES:
        df = _load_one_csv(csv_dir, name)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = _binarize_pathology(df)
    df["density_bin"] = df["breast_density"].apply(_density_bin)
    df["dataset"] = "cbis-ddsm"

    if resolve_paths:
        df["image_abs_path"] = df["image file path"].apply(
            lambda p: _resolve_image_path(image_dir, str(p)) if pd.notna(p) else None
        )
    else:
        df["image_abs_path"] = pd.NA

    return df


def build_patient_splits(
    df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """Build patient-disjoint GroupKFold splits.

    Returns a dict with:
      - `n_total_cases`, `n_unique_patients`
      - `official_train_test`: lists of patient_ids
      - `fold_0` through `fold_{n_folds-1}`: train_patients, val_patients
    """
    from sklearn.model_selection import GroupKFold

    out = {
        "n_total_cases": int(len(df)),
        "n_unique_patients": int(df["patient_id"].nunique()),
    }
    out["official_train_test"] = {
        "train_patients": sorted(
            df[df["split_official"] == "train"]["patient_id"].unique().tolist()
        ),
        "test_patients": sorted(
            df[df["split_official"] == "test"]["patient_id"].unique().tolist()
        ),
    }

    gkf = GroupKFold(n_splits=n_folds)
    groups = df["patient_id"].values
    for k, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups)):
        train_pat = sorted(df.iloc[train_idx]["patient_id"].unique().tolist())
        val_pat = sorted(df.iloc[val_idx]["patient_id"].unique().tolist())
        out[f"fold_{k}"] = {"train_patients": train_pat, "val_patients": val_pat}
    return out


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv_dir",
        default="data/raw/cbis-ddsm/",
        help="Directory holding the 4 CBIS-DDSM description CSVs",
    )
    parser.add_argument(
        "--image_dir",
        default="data/raw/cbis-ddsm/images/",
        help="Directory where NBIA wrote DICOM files",
    )
    parser.add_argument(
        "--out_dir",
        default="data/processed/",
        help="Directory to write parquet + splits.json",
    )
    parser.add_argument(
        "--n_folds", type=int, default=5,
        help="Number of GroupKFold patient-disjoint folds",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for fold reproducibility",
    )
    parser.add_argument(
        "--resolve_paths", action="store_true",
        help="Walk image_dir to resolve absolute paths (slow on first run)",
    )
    args = parser.parse_args(argv)

    csv_dir = Path(args.csv_dir).resolve()
    image_dir = Path(args.image_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[cbis_label_preprocessor] csv_dir={csv_dir}")
    print(f"[cbis_label_preprocessor] image_dir={image_dir}")
    print(f"[cbis_label_preprocessor] out_dir={out_dir}")

    df = build_unified_manifest(csv_dir, image_dir, resolve_paths=args.resolve_paths)
    print(f"[cbis_label_preprocessor] unified rows: {len(df)} cases, "
          f"{df['patient_id'].nunique()} unique patients")
    print(f"[cbis_label_preprocessor] pathology: {dict(df['pathology_binary'].value_counts())}")
    print(f"[cbis_label_preprocessor] density bins: {dict(df['density_bin'].value_counts().sort_index())}")
    print(f"[cbis_label_preprocessor] lesion types: {dict(df['lesion_type'].value_counts())}")

    parquet_path = out_dir / "cbis_unified.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"[cbis_label_preprocessor] wrote {parquet_path} ({parquet_path.stat().st_size/1024:.1f} KB)")

    splits = build_patient_splits(df, n_folds=args.n_folds, seed=args.seed)
    splits_path = out_dir / "cbis_splits.json"
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"[cbis_label_preprocessor] wrote {splits_path}")

    # Report sanity checks
    fold0 = splits["fold_0"]
    overlap = set(fold0["train_patients"]) & set(fold0["val_patients"])
    print(f"[cbis_label_preprocessor] fold 0 train/val overlap: {len(overlap)} (must be 0)")
    print("[cbis_label_preprocessor] DONE")


if __name__ == "__main__":
    main()
