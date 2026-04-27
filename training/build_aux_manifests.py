"""Build manifests for the auxiliary datasets MIAS and DMID.

Both datasets use the MIAS labeling convention (see
peipa.essex.ac.uk/info/mias.html). Each row of Info.txt looks like:

    IMG001  G  CIRC  B  1234  5678  90

Columns:
    0: image_id (e.g., IMG001 in DMID, mdb001 in MIAS)
    1: background_tissue: F=Fatty / G=Fatty-glandular / D=Dense
    2: abnormality_type: CIRC / SPIC / MISC / CALC / ARCH / ASYM / NORM
    3: severity: M=Malignant / B=Benign / N=Normal (when abnormal)
                 (NORM rows have no severity field)
    4-6: x, y, radius (only for abnormal cases)

Output: data/processed/<dataset>_manifest.csv with the unified schema:
    path, label, density, patient_id, dataset, abnormality_type
"""

from __future__ import annotations

import csv
from pathlib import Path

# Background tissue letter -> BI-RADS density bin (0-indexed: 0=D1 .. 3=D4)
# MIAS uses 3 categories (F/G/D) which roughly map to BI-RADS:
#   F (Fatty)             -> D1 (low density)
#   G (Fatty-glandular)   -> D2 (scattered)
#   D (Dense)             -> D3 (heterogeneously dense) and D4 (extremely dense)
# We map F->0, G->1, D->2 as a coarse approximation. Reviewer should be aware
# this is a 3-bin estimate, not the 4-bin BI-RADS.
TISSUE_TO_DENSITY = {"F": 0, "G": 1, "D": 2}


def parse_mias_info(info_path: Path) -> list[dict]:
    """Parse MIAS-style Info.txt and return per-image rows.

    Multiple rows per image are collapsed: an image is "malignant" if any
    listed abnormality is M, "benign" if any is B (and no M), else "normal".
    Each row records the worst (most malignant) finding.
    """
    rows_by_id: dict[str, dict] = {}
    with open(info_path) as f:
        for raw in f:
            parts = raw.strip().split()
            if not parts:
                continue
            img_id = parts[0]
            tissue = parts[1] if len(parts) > 1 else None
            abnorm = parts[2] if len(parts) > 2 else None
            severity = parts[3] if len(parts) > 3 else None
            x = parts[4] if len(parts) > 4 else None
            y = parts[5] if len(parts) > 5 else None
            radius = parts[6] if len(parts) > 6 else None

            density = TISSUE_TO_DENSITY.get(tissue, -1) if tissue else -1
            label_letter = "N"
            if abnorm == "NORM" or severity is None:
                label_letter = "N"
            elif severity == "M":
                label_letter = "M"
            elif severity == "B":
                label_letter = "B"

            existing = rows_by_id.get(img_id)
            if existing is None:
                rows_by_id[img_id] = {
                    "image_id": img_id,
                    "tissue": tissue,
                    "density": density,
                    "label_letter": label_letter,
                    "abnormality_type": abnorm,
                    "x": x, "y": y, "radius": radius,
                }
            else:
                # Promote to M if any row says M; promote to B if any says B
                # and existing is N.
                if label_letter == "M":
                    existing["label_letter"] = "M"
                elif label_letter == "B" and existing["label_letter"] == "N":
                    existing["label_letter"] = "B"
    out = []
    for img_id, r in rows_by_id.items():
        # Binary label: malignant=1, else 0
        out.append({
            "image_id": img_id,
            "label": 1 if r["label_letter"] == "M" else 0,
            "density": int(r["density"]),
            "patient_id": img_id,  # MIAS/DMID treat each image as its own case
            "abnormality_type": r["abnormality_type"] or "NORM",
            "tissue": r["tissue"] or "?",
        })
    return out


def find_image_path(image_dir: Path, image_id: str, suffixes=(".pgm", ".tif", ".tiff", ".png", ".jpg")) -> Path | None:
    """Locate an image file given its image_id, trying each suffix."""
    # Direct match in image_dir
    for suffix in suffixes:
        candidate = image_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    # Recursive search
    for suffix in suffixes:
        for match in image_dir.rglob(f"{image_id}{suffix}"):
            return match
    return None


def build_mias_manifest(
    info_path: Path,
    image_dir: Path,
    output_csv: Path,
    dataset_name: str = "mias",
) -> None:
    """Build the MIAS manifest from Info.txt and the all-mias/ folder."""
    print(f"[mias] parsing {info_path}")
    rows = parse_mias_info(info_path)
    n_resolved = 0
    out_rows = []
    for r in rows:
        path = find_image_path(image_dir, r["image_id"])
        if path is None:
            continue
        n_resolved += 1
        out_rows.append({
            "path": str(path.resolve()),
            "label": r["label"],
            "density": r["density"],
            "patient_id": r["patient_id"],
            "dataset": dataset_name,
            "abnormality_type": r["abnormality_type"],
            "tissue": r["tissue"],
        })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[mias] {dataset_name}: parsed {len(rows)} rows, resolved {n_resolved} images")
    print(f"[mias] wrote {output_csv}")
    pos = sum(r["label"] for r in out_rows)
    print(f"[mias] {dataset_name}: {len(out_rows)} cases, {pos} malignant, "
          f"{len(out_rows) - pos} benign/normal")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    # MIAS
    mias_info = repo_root / "data" / "raw" / "mias" / "Info.txt"
    mias_images = repo_root / "data" / "raw" / "mias" / "all-mias"
    if mias_info.exists() and mias_images.exists():
        print("=" * 60)
        build_mias_manifest(
            info_path=mias_info,
            image_dir=mias_images,
            output_csv=out_dir / "mias_manifest.csv",
            dataset_name="mias",
        )
    else:
        print(f"[mias] missing: info={mias_info.exists()} images={mias_images.exists()}")

    # DMID
    dmid_info = repo_root / "data" / "raw" / "dmid" / "TIFF Images" / "TIFF Images" / "Info.txt"
    dmid_images = repo_root / "data" / "raw" / "dmid" / "TIFF Images" / "TIFF Images"
    if dmid_info.exists() and dmid_images.exists():
        print("=" * 60)
        build_mias_manifest(
            info_path=dmid_info,
            image_dir=dmid_images,
            output_csv=out_dir / "dmid_manifest.csv",
            dataset_name="dmid",
        )
    else:
        print(f"[dmid] missing: info={dmid_info.exists()} images={dmid_images.exists()}")
        # Try alternate Info.txt location
        for alt in (repo_root / "data" / "raw" / "dmid").rglob("Info.txt"):
            print(f"[dmid] found alt Info.txt: {alt}")
        for alt_dir in [d for d in (repo_root / "data" / "raw" / "dmid").iterdir() if d.is_dir()]:
            print(f"[dmid] folder: {alt_dir}")


if __name__ == "__main__":
    main()
