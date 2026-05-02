"""Build CBIS-DDSM .npy cache (518x518) from DICOMs to speed up training ~5x.

Reads paths from a CBIS manifest, runs preprocess_dicom() per row, saves
.npy under cache_root preserving the relative directory structure of the
original DICOM tree (rooted at images/manifest-XXX/...).

Owner: 🔬 Pod (Research Lead, BU3)
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import preprocess_dicom


def _process_one(src: str, dst: Path, target_size: int) -> tuple:
    if dst.exists():
        return ("skip", str(dst), None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        img = preprocess_dicom(src, target_size=target_size, clahe=False, return_3channel=False)
        np.save(str(dst), img.astype(np.float16))
        return ("ok", str(dst), None)
    except Exception as e:
        return ("err", str(dst), f"{type(e).__name__}: {str(e)[:200]}")


def _resolve_dst(src: str, cache_root: Path) -> Path:
    """Mirror images/manifest-XXX/... structure under cache_root, swap .dcm -> .npy."""
    src_norm = src.replace("\\", "/")
    marker = "cbis-ddsm/images/"
    idx = src_norm.find(marker)
    if idx < 0:
        # fallback: full path stem
        rel = Path(src_norm).name
    else:
        rel = src_norm[idx + len(marker):]
    rel_npy = rel.rsplit(".", 1)[0] + ".npy"
    return cache_root / rel_npy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, action="append", help="One or more manifest CSVs.")
    p.add_argument("--cache_root", required=True)
    p.add_argument("--target_size", type=int, default=518)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    tasks = []
    seen_src = set()
    for mp in args.manifest:
        df = pd.read_csv(mp)
        for src in df["path"].tolist():
            if src in seen_src:
                continue
            seen_src.add(src)
            dst = _resolve_dst(src, cache_root)
            tasks.append((src, dst, args.target_size))

    n = len(tasks)
    print(f"Total unique DICOMs: {n} | workers: {args.workers} | target {args.target_size}px")
    print(f"Cache root: {cache_root}")
    sys.stdout.flush()

    ok = err = skip = 0
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_one, s, d, ts): s for s, d, ts in tasks}
        for i, fut in enumerate(as_completed(futs), start=1):
            status, dst, msg = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                err += 1
                errors.append((dst, msg))
            if i % 100 == 0 or i == n:
                print(f"  [{i:5d}/{n}] ok={ok} skip={skip} err={err}")
                sys.stdout.flush()

    print(f"\nDONE: ok={ok} skip={skip} err={err}")
    if errors:
        print(f"\nFirst 10 errors:")
        for d, m in errors[:10]:
            print(f"  {d}: {m}")

    # Marker so monitor knows we're done
    (cache_root / "_BUILD_DONE.txt").write_text(f"ok={ok} skip={skip} err={err}\n")


if __name__ == "__main__":
    main()
