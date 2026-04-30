"""Build CBIS-DDSM train/val manifests from cbis_unified.parquet + cbis_splits.json.

The parquet stores UID-based DICOM paths; on disk NBIA lays out files under
timestamp-based dirs. We resolve by scanning all DICOMs once, building a
case-dir -> rel-path dict (full mammogram only), then mapping each parquet row.

Outputs four CSVs in data/processed/:
  - cbis_baseline_train.csv          (Mac path prefix)
  - cbis_baseline_val.csv            (Mac path prefix)
  - cbis_baseline_train_server.csv   (Windows server prefix)
  - cbis_baseline_val_server.csv     (Windows server prefix)

Schema matches CMMD manifests: path, label, density, patient_id, dataset

Owner: 🔬 Pod (Research Lead, BU3)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PAPER03 = Path(__file__).resolve().parent.parent
PROCESSED = PAPER03 / "data" / "processed"
IMAGE_DIR = PAPER03 / "data" / "raw" / "cbis-ddsm" / "images"

MAC_RAW_PREFIX = str(IMAGE_DIR) + "/"
SERVER_RAW_PREFIX = "C:/paper-03/data/raw/cbis-ddsm/images/"


def main():
    df = pd.read_parquet(PROCESSED / "cbis_unified.parquet")
    with open(PROCESSED / "cbis_splits.json") as f:
        splits = json.load(f)

    print(f"[1/5] Scanning DICOMs under {IMAGE_DIR} ...")
    uid_to_relpath = {}
    skipped_roi_or_cropped = 0
    total = 0
    for dcm in IMAGE_DIR.rglob("*.dcm"):
        total += 1
        s = str(dcm)
        if "ROI mask" in s or "cropped" in s:
            skipped_roi_or_cropped += 1
            continue
        # Layout: images/manifest-XXX/CBIS-DDSM/<case_dir>/<study_ts>/<series>/N-1.dcm
        # case_dir is 3 levels up from the .dcm file
        try:
            case_dir = dcm.parents[2].name
        except IndexError:
            continue
        rel = dcm.relative_to(IMAGE_DIR).as_posix()
        # Prefer the canonical case_dir entry (no `_1`, `_2` suffix on disk
        # only happens for ROI-mask/cropped which we already skipped).
        uid_to_relpath.setdefault(case_dir, rel)

    print(f"  total .dcm scanned: {total}")
    print(f"  skipped (ROI mask / cropped): {skipped_roi_or_cropped}")
    print(f"  unique full-mammogram case dirs: {len(uid_to_relpath)}")

    print("[2/5] Resolving parquet rows to on-disk paths ...")
    def case_of(row):
        ifp = row["image file path"]
        if not isinstance(ifp, str):
            return None
        return ifp.split("/", 1)[0]

    df["case_dir"] = df.apply(case_of, axis=1)
    df["rel_path"] = df["case_dir"].map(uid_to_relpath)
    n_unresolved = df["rel_path"].isna().sum()
    print(f"  resolved: {len(df) - n_unresolved} / {len(df)} ({n_unresolved} unresolved -> dropped)")
    df = df.dropna(subset=["rel_path"]).copy()

    print("[3/5] Filtering bad density rows (density_bin < 0) ...")
    before = len(df)
    df = df[df["density_bin"] >= 0].copy()
    print(f"  kept {len(df)} (dropped {before - len(df)})")

    print("[4/5] Applying patient-level fold_0 split ...")
    fold0 = splits["fold_0"]
    train_pids = set(fold0["train_patients"])
    val_pids = set(fold0["val_patients"])

    train_df = df[df["patient_id"].isin(train_pids)].copy()
    val_df = df[df["patient_id"].isin(val_pids)].copy()

    leak = set(train_df["patient_id"]) & set(val_df["patient_id"])
    if leak:
        raise RuntimeError(f"PATIENT LEAK between train/val: {leak}")

    print(f"  train: {len(train_df)} samples, {train_df['patient_id'].nunique()} patients")
    print(f"  val:   {len(val_df)} samples, {val_df['patient_id'].nunique()} patients")

    def _emit(sub: pd.DataFrame, outpath: Path, prefix: str) -> int:
        out = pd.DataFrame({
            "path": prefix + sub["rel_path"],
            "label": sub["label"].astype(int),
            "density": sub["density_bin"].astype(int),
            "patient_id": sub["patient_id"],
            "dataset": "cbis-ddsm",
        })
        out.to_csv(outpath, index=False)
        return len(out)

    print("[5/5] Writing manifests ...")
    n_train_mac = _emit(train_df, PROCESSED / "cbis_baseline_train.csv", MAC_RAW_PREFIX)
    n_val_mac = _emit(val_df, PROCESSED / "cbis_baseline_val.csv", MAC_RAW_PREFIX)
    n_train_srv = _emit(train_df, PROCESSED / "cbis_baseline_train_server.csv", SERVER_RAW_PREFIX)
    n_val_srv = _emit(val_df, PROCESSED / "cbis_baseline_val_server.csv", SERVER_RAW_PREFIX)
    print(f"  cbis_baseline_train.csv:        {n_train_mac} rows  (Mac prefix)")
    print(f"  cbis_baseline_val.csv:          {n_val_mac} rows  (Mac prefix)")
    print(f"  cbis_baseline_train_server.csv: {n_train_srv} rows  (Windows server prefix)")
    print(f"  cbis_baseline_val_server.csv:   {n_val_srv} rows  (Windows server prefix)")

    print("\n=== label distribution (train) ===")
    print(train_df["label"].value_counts().to_string())
    print("\n=== label distribution (val) ===")
    print(val_df["label"].value_counts().to_string())
    print("\n=== density distribution (train) ===")
    print(train_df["density_bin"].value_counts().sort_index().to_string())
    print("\n=== density distribution (val) ===")
    print(val_df["density_bin"].value_counts().sort_index().to_string())

    print("\n=== sample rows ===")
    print(pd.read_csv(PROCESSED / "cbis_baseline_train.csv").head(3).to_string())


if __name__ == "__main__":
    main()
