"""Inspect Mammo-CLIP checkpoint structure (one-shot diagnostic).

Run: python3 _inspect_mammo_clip.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

CKPT_DIR = Path(__file__).parent / "pretrained_weights" / "shawn24__Mammo-CLIP" / "Pre-trained-checkpoints"


def inspect(path: Path, show_keys: int = 60) -> None:
    print("=" * 80)
    print(f"FILE: {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
    print("=" * 80)
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    print(f"TOP-LEVEL TYPE: {type(ckpt).__name__}")

    if isinstance(ckpt, dict):
        print(f"TOP-LEVEL KEYS: {list(ckpt.keys())}")
        for k, v in ckpt.items():
            if hasattr(v, "shape"):
                print(f"  [{k}] tensor shape={tuple(v.shape)} dtype={v.dtype}")
            elif isinstance(v, dict):
                print(f"  [{k}] dict ({len(v)} entries)")
            elif isinstance(v, (int, float, str, bool)):
                print(f"  [{k}] {type(v).__name__} = {v!r}")
            else:
                print(f"  [{k}] type={type(v).__name__}")

        # Try common keys for state_dict
        sd = None
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                sd = ckpt[key]
                print(f"\nUsing state_dict at key: {key!r}  ({len(sd)} tensors)")
                break

        if sd is None and all(hasattr(v, "shape") for v in ckpt.values()):
            sd = ckpt
            print("\nTop-level dict appears to be a flat state_dict")

        if sd is not None:
            keys = list(sd.keys())
            print(f"\nFirst {min(show_keys, len(keys))} keys:")
            for k in keys[:show_keys]:
                t = sd[k]
                if hasattr(t, "shape"):
                    print(f"   {k}  ->  {tuple(t.shape)}")
                else:
                    print(f"   {k}  ->  (non-tensor)")

            # Heuristic prefix grouping
            from collections import Counter

            prefixes = Counter()
            for k in keys:
                head = k.split(".")[0]
                prefixes[head] += 1
            print(f"\nTop-level prefixes (count): {prefixes.most_common(20)}")

            # Look for stem / head clues
            print("\nKeys matching 'classifier' / 'fc' / 'head' / 'proj' / 'logit':")
            for k in keys:
                low = k.lower()
                if any(s in low for s in ("classifier", "fc.", "head.", "proj", "logit_scale", "text", "token", "embed")):
                    t = sd[k]
                    sh = tuple(t.shape) if hasattr(t, "shape") else "?"
                    print(f"   {k}  ->  {sh}")

            # Find conv/stem layer 0
            print("\nFirst conv layer candidates (look for stem):")
            for k in keys[:20]:
                if "conv" in k.lower() or "stem" in k.lower() or k.endswith(".weight"):
                    t = sd[k]
                    if hasattr(t, "shape") and len(t.shape) == 4:
                        print(f"   {k}  ->  {tuple(t.shape)}")

        # Config dump
        for cfg_key in ("config", "cfg", "args", "hparams"):
            if cfg_key in ckpt:
                print(f"\n[{cfg_key}] -> {ckpt[cfg_key]!r}")
    print()


def main() -> int:
    for fname in ("b2-model-best-epoch-10.tar", "b5-model-best-epoch-7.tar"):
        p = CKPT_DIR / fname
        if not p.exists():
            print(f"MISSING: {p}", file=sys.stderr)
            continue
        try:
            inspect(p)
        except Exception as exc:
            print(f"ERROR loading {p}: {exc}")
            import traceback

            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
