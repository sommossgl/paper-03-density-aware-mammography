"""Custom loader for Mammo-CLIP foundation-model weights.

Mammo-CLIP (Ghosh et al., MICCAI 2024; HuggingFace `shawn24/Mammo-CLIP`) is a
CLIP-style vision-language model trained on mammography image and report pairs.
The public release ships PyTorch `.tar` checkpoints, not a HuggingFace
AutoModel package, so we build the vision encoder by hand and copy weights from
the saved state dict.

Architecture (verified by inspecting the actual checkpoint, 2026-04-27)
-----------------------------------------------------------------------
The checkpoint state_dict uses the **lukemelas/EfficientNet-PyTorch** naming
convention, NOT timm. Keys look like:

    image_encoder._conv_stem.weight       (note: leading underscore)
    image_encoder._bn0.weight
    image_encoder._blocks.0._depthwise_conv.weight
    image_encoder._blocks.0._se_reduce.weight

This matches `from efficientnet_pytorch import EfficientNet`. The earlier
timm-based loader produced matched=0 because the architectures use different
internal block names. lukemelas matches exactly: matched=850, missing=2 (just
the `_fc` head we drop intentionally), unexpected=0.

Pretraining input was **3-channel** at 1520 x 912 (verified: checkpoint
`_conv_stem.weight` has shape (48, 3, 3, 3), so 3 input channels). The
mean/std normalization in the upstream YAML is 0.3089 / 0.2505, applied per
channel.

Caveats
-------
* The earlier release notes mentioned grayscale pretraining; the actual saved
  checkpoint is 3-channel. Always pass `in_chans=3` (default).
* If you need a 1-channel encoder for some reason, set `in_chans=1` and the
  loader will average across the 3 input channels of the checkpoint conv_stem.
* lukemelas EfficientNet feature dim: 1408 (B2), 2048 (B5).

Smoke test
----------
    cd papers/paper-03/training
    python3 mammo_clip_loader.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CKPT_DIR = (
    Path(__file__).resolve().parent
    / "pretrained_weights"
    / "shawn24__Mammo-CLIP"
    / "Pre-trained-checkpoints"
)

CHECKPOINT_FILES: dict[str, str] = {
    "b2": "b2-model-best-epoch-10.tar",
    "b5": "b5-model-best-epoch-7.tar",
}

LUKEMELAS_MODEL_NAMES: dict[str, str] = {
    "b2": "efficientnet-b2",
    "b5": "efficientnet-b5",
}

FEATURE_DIMS: dict[str, int] = {"b2": 1408, "b5": 2048}

# Recommended input geometry from upstream YAML. 1520 x 912 in pretraining.
RECOMMENDED_INPUT_HW: tuple[int, int] = (1520, 912)
RECOMMENDED_SQUARE_SIZE: int = 1520

# Per-channel normalization (upstream YAML, broadcast to 3 channels).
MAMMO_CLIP_NORMALIZATION: dict[str, list[float]] = {
    "mean": [0.3089279, 0.3089279, 0.3089279],
    "std": [0.25053555, 0.25053555, 0.25053555],
}

# State-dict prefix for the image encoder inside the saved blob.
IMAGE_ENCODER_PREFIX: str = "image_encoder."


# ---------------------------------------------------------------------------
# Encoder wrapper
# ---------------------------------------------------------------------------

@dataclass
class LoadReport:
    """Diagnostic info from a Mammo-CLIP weight load."""
    matched: int
    missing: list[str]
    unexpected: list[str]
    skipped_text: int
    skipped_other: int
    conv_stem_expanded: bool


class MammoCLIPVisionEncoder(nn.Module):
    """Vision-only wrapper around lukemelas EfficientNet for Mammo-CLIP.

    Forward returns the pooled feature vector ((B, feature_dim)). Use
    `forward_features` to retrieve the spatial feature map ((B, C, H, W)).
    """

    def __init__(self, variant: Literal["b2", "b5"], in_chans: int = 3):
        super().__init__()
        from efficientnet_pytorch import EfficientNet
        self.variant = variant
        self.in_chans = in_chans
        self.feature_dim = FEATURE_DIMS[variant]
        # Build base lukemelas encoder. We will overwrite weights with
        # checkpoint values via load_mammo_clip_weights.
        self.model = EfficientNet.from_name(
            LUKEMELAS_MODEL_NAMES[variant], in_channels=in_chans
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial features (B, C, H, W)."""
        return self.model.extract_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled features (B, feature_dim)."""
        feat = self.model.extract_features(x)
        pooled = self.model._avg_pooling(feat).flatten(1)
        return pooled


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def load_mammo_clip_weights(
    encoder: MammoCLIPVisionEncoder,
    checkpoint_path: Path | str,
    strict: bool = False,
) -> LoadReport:
    """Load Mammo-CLIP image-encoder weights into a `MammoCLIPVisionEncoder`.

    Pipeline:
        1. `torch.load` the .tar file (it is a pickled dict, not a tarball).
        2. Pull the inner state_dict from key `"model"`.
        3. Filter to keys starting with `"image_encoder."` and strip that
           prefix. The remaining keys begin with `_conv_stem`, `_bn0`,
           `_blocks.0._depthwise_conv`, etc., matching lukemelas naming.
        4. Drop the `_fc.*` classifier head (we add our own at finetune time)
           and any `pool.*` keys.
        5. If the wrapper was built with `in_chans != 3`, expand the
           `_conv_stem.weight` tensor on the fly (3 -> N by averaging).
        6. `load_state_dict(strict=False)` and return a `LoadReport`.

    Args:
        encoder: target wrapper.
        checkpoint_path: path to the .tar file.
        strict: if True, raise on any missing or unexpected key after mapping.
            Default False because the upstream checkpoint includes the `_fc`
            classifier head which we intentionally drop.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Mammo-CLIP checkpoint not found: {checkpoint_path}")

    blob = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)

    # Locate state dict.
    if not isinstance(blob, dict):
        raise RuntimeError(
            f"Unexpected checkpoint top-level type {type(blob).__name__}; expected dict"
        )
    state_dict: dict[str, torch.Tensor]
    for k in ("model", "state_dict", "model_state_dict"):
        if k in blob and isinstance(blob[k], dict):
            state_dict = blob[k]  # type: ignore[assignment]
            break
    else:
        if all(isinstance(v, torch.Tensor) for v in blob.values()):
            state_dict = blob  # type: ignore[assignment]
        else:
            raise RuntimeError(
                f"No state_dict located in checkpoint top-level keys: "
                f"{list(blob.keys())}"
            )

    # Strip optional `module.` (DDP) prefix if present.
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            cleaned[k[len("module."):]] = v
        else:
            cleaned[k] = v

    # Filter to image-encoder keys, strip the outer prefix.
    mapped: dict[str, torch.Tensor] = {}
    skipped_text = 0
    skipped_other = 0
    for k, v in cleaned.items():
        if k.startswith(IMAGE_ENCODER_PREFIX):
            inner = k[len(IMAGE_ENCODER_PREFIX):]
            # Drop the upstream classifier head. lukemelas EfficientNet has
            # `_fc.weight` and `_fc.bias` which we always drop because we add
            # our own classifier at finetune time.
            if inner.startswith(("_fc.", "pool.", "fc.")):
                skipped_other += 1
                continue
            mapped[inner] = v
        elif k.startswith(("text_encoder.", "text_projection", "image_projection",
                           "logit_scale")):
            skipped_text += 1
        else:
            skipped_other += 1

    # Expand conv_stem if in_chans does not match the checkpoint.
    expanded = False
    if "_conv_stem.weight" in mapped:
        ckpt_in_chans = mapped["_conv_stem.weight"].shape[1]
        target_in = encoder.in_chans
        if ckpt_in_chans != target_in:
            w = mapped["_conv_stem.weight"]
            if target_in > ckpt_in_chans:
                # Expand by averaging then replicating.
                avg = w.mean(dim=1, keepdim=True)
                mapped["_conv_stem.weight"] = avg.repeat(1, target_in, 1, 1) * (
                    ckpt_in_chans / target_in
                )
            else:
                # Reduce by averaging across input channels.
                mapped["_conv_stem.weight"] = w.mean(dim=1, keepdim=True)
            expanded = True

    # Load into the lukemelas inner module (encoder.model).
    result = encoder.model.load_state_dict(mapped, strict=strict)
    matched = len(mapped) - len(result.unexpected_keys)

    return LoadReport(
        matched=matched,
        missing=list(result.missing_keys),
        unexpected=list(result.unexpected_keys),
        skipped_text=skipped_text,
        skipped_other=skipped_other,
        conv_stem_expanded=expanded,
    )


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_mammo_clip(
    variant: Literal["b2", "b5"] = "b5",
    checkpoint_path: Optional[Path | str] = None,
    in_chans: int = 3,
    strict: bool = False,
    pretrained_init: bool = False,  # unused, kept for backwards compat
) -> tuple[MammoCLIPVisionEncoder, LoadReport]:
    """Construct a Mammo-CLIP vision encoder and load the published weights.

    Args:
        variant: `"b2"` (1408-d features) or `"b5"` (2048-d features). Default
            `"b5"` (the variant emphasized in the MICCAI 2024 paper).
        checkpoint_path: explicit override; defaults to the paper-03 cache.
        in_chans: 3 (default, matches checkpoint and our 3-channel pipeline)
            or 1 (averages across input channels of the checkpoint conv_stem).
        strict: if True, raise on any missing/unexpected keys after mapping.
        pretrained_init: kept for backwards compat with the older API; ignored.

    Returns:
        (encoder, report) tuple. `encoder.feature_dim` gives the pooled-feature
        dimension feeding the classifier head.
    """
    if variant not in CHECKPOINT_FILES:
        raise ValueError(f"Unknown Mammo-CLIP variant {variant!r}; expected b2 or b5")
    if checkpoint_path is None:
        checkpoint_path = DEFAULT_CKPT_DIR / CHECKPOINT_FILES[variant]
    encoder = MammoCLIPVisionEncoder(variant=variant, in_chans=in_chans)
    report = load_mammo_clip_weights(encoder, checkpoint_path, strict=strict)
    return encoder, report


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("[mammo_clip_loader] smoke test starting...")
    print(f"[mammo_clip_loader] checkpoint dir = {DEFAULT_CKPT_DIR}")

    for variant in ("b2", "b5"):
        encoder, report = build_mammo_clip(variant=variant, in_chans=3)
        print(
            f"[mammo_clip_loader] variant={variant} feature_dim={encoder.feature_dim} "
            f"matched={report.matched} missing={len(report.missing)} "
            f"unexpected={len(report.unexpected)} skipped_text={report.skipped_text} "
            f"skipped_other={report.skipped_other} stem_expanded={report.conv_stem_expanded}"
        )
        if report.missing:
            print(f"  missing (sample): {report.missing[:3]}")
        if report.unexpected:
            print(f"  unexpected (sample): {report.unexpected[:3]}")

        # Forward pass.
        encoder.eval()
        size = 256 if variant == "b2" else 518
        with torch.no_grad():
            x = torch.randn(1, 3, size, size)
            feat = encoder(x)
        print(
            f"  forward OK | input=(1, 3, {size}, {size}) -> feat.shape={tuple(feat.shape)} "
            f"dim={feat.shape[-1]}"
        )

    print("[mammo_clip_loader] smoke test PASSED")
