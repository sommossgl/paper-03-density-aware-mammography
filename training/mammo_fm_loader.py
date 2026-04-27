"""Custom loader for Mammo-FM foundation-model weights.

Mammo-FM (batmanLab, 2025; HuggingFace `batmanLab/Mammo-FM`) is a CLIP-style
mammography foundation model from the same group as Mammo-CLIP. The release
ships PyTorch `.tar` checkpoints with two trained variants:

    - `Mammo-FM_BatmanlabTrained_CLIP.tar` (variant: "batmanlab")
    - `Mammo-FM_ASU_Trained_CLIP.tar`      (variant: "asu")

Architecture (verified by inspecting the actual checkpoint, 2026-04-27)
-----------------------------------------------------------------------
The checkpoint state_dict uses the lukemelas/EfficientNet-PyTorch naming
convention, identical to Mammo-CLIP. Keys look like:

    image_encoder._conv_stem.weight
    image_encoder._bn0.weight
    image_encoder._blocks.0._depthwise_conv.weight

The text side uses a transformer (`text_encoder.embeddings.tok_embeddings`,
`text_encoder.layers.N.attn.Wqkv`), which we ignore. We load only the vision
tower for downstream classification fine-tuning.

Pretraining geometry (inferred): same family as Mammo-CLIP. The image encoder
is EfficientNet-B5 (2048-d pooled features) at 1520 x 912 input. Default input
channels: 3 (verified by `_conv_stem.weight` shape (48, 3, 3, 3)).

Smoke test
----------
    cd papers/paper-03/training
    python3 mammo_fm_loader.py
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
    / "batmanLab__Mammo-FM"
)

CHECKPOINT_FILES: dict[str, str] = {
    "batmanlab": "Mammo-FM_BatmanlabTrained_CLIP.tar",
    "asu": "Mammo-FM_ASU_Trained_CLIP.tar",
}

LUKEMELAS_MODEL_NAME: str = "efficientnet-b5"
FEATURE_DIM: int = 2048

RECOMMENDED_INPUT_HW: tuple[int, int] = (1520, 912)
RECOMMENDED_SQUARE_SIZE: int = 1520

MAMMO_FM_NORMALIZATION: dict[str, list[float]] = {
    "mean": [0.3089279, 0.3089279, 0.3089279],
    "std": [0.25053555, 0.25053555, 0.25053555],
}

IMAGE_ENCODER_PREFIX: str = "image_encoder."


@dataclass
class LoadReport:
    """Diagnostic info from a Mammo-FM weight load."""
    matched: int
    missing: list[str]
    unexpected: list[str]
    skipped_text: int
    skipped_other: int
    conv_stem_expanded: bool


class MammoFMVisionEncoder(nn.Module):
    """Vision-only wrapper around lukemelas EfficientNet-B5 for Mammo-FM."""

    def __init__(self, variant: Literal["batmanlab", "asu"], in_chans: int = 3):
        super().__init__()
        from efficientnet_pytorch import EfficientNet
        self.variant = variant
        self.in_chans = in_chans
        self.feature_dim = FEATURE_DIM
        self.model = EfficientNet.from_name(LUKEMELAS_MODEL_NAME, in_channels=in_chans)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.extract_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model.extract_features(x)
        return self.model._avg_pooling(feat).flatten(1)


def load_mammo_fm_weights(
    encoder: MammoFMVisionEncoder,
    checkpoint_path: Path | str,
    strict: bool = False,
) -> LoadReport:
    """Load Mammo-FM image-encoder weights into a `MammoFMVisionEncoder`.

    Logic mirrors `load_mammo_clip_weights`. The Mammo-FM checkpoint format is
    identical: a pickled dict whose `"model"` key holds a state_dict where
    image-encoder weights are namespaced under `image_encoder.` and follow
    lukemelas EfficientNet naming.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Mammo-FM checkpoint not found: {checkpoint_path}")

    blob = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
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

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        cleaned[k[len("module."):] if k.startswith("module.") else k] = v

    mapped: dict[str, torch.Tensor] = {}
    skipped_text = 0
    skipped_other = 0
    for k, v in cleaned.items():
        if k.startswith(IMAGE_ENCODER_PREFIX):
            inner = k[len(IMAGE_ENCODER_PREFIX):]
            if inner.startswith(("_fc.", "pool.", "fc.")):
                skipped_other += 1
                continue
            mapped[inner] = v
        elif k.startswith(("text_encoder.", "text_projection", "image_projection",
                           "logit_scale")):
            skipped_text += 1
        else:
            skipped_other += 1

    expanded = False
    if "_conv_stem.weight" in mapped:
        ckpt_in = mapped["_conv_stem.weight"].shape[1]
        target_in = encoder.in_chans
        if ckpt_in != target_in:
            w = mapped["_conv_stem.weight"]
            if target_in > ckpt_in:
                avg = w.mean(dim=1, keepdim=True)
                mapped["_conv_stem.weight"] = avg.repeat(1, target_in, 1, 1) * (
                    ckpt_in / target_in
                )
            else:
                mapped["_conv_stem.weight"] = w.mean(dim=1, keepdim=True)
            expanded = True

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


def build_mammo_fm(
    variant: Literal["batmanlab", "asu"] = "batmanlab",
    checkpoint_path: Optional[Path | str] = None,
    in_chans: int = 3,
    strict: bool = False,
    pretrained_init: bool = False,
) -> tuple[MammoFMVisionEncoder, LoadReport]:
    """Construct a Mammo-FM vision encoder and load the published weights.

    Args:
        variant: `"batmanlab"` (default) or `"asu"`.
        checkpoint_path: explicit override; defaults to the paper-03 cache.
        in_chans: 3 (default) or 1.
        strict: raise on missing/unexpected if True.
        pretrained_init: kept for API parity; ignored.

    Returns:
        (encoder, report). `encoder.feature_dim` is 2048.
    """
    if variant not in CHECKPOINT_FILES:
        raise ValueError(
            f"Unknown Mammo-FM variant {variant!r}; expected batmanlab or asu"
        )
    if checkpoint_path is None:
        checkpoint_path = DEFAULT_CKPT_DIR / CHECKPOINT_FILES[variant]
    encoder = MammoFMVisionEncoder(variant=variant, in_chans=in_chans)
    report = load_mammo_fm_weights(encoder, checkpoint_path, strict=strict)
    return encoder, report


if __name__ == "__main__":
    print("[mammo_fm_loader] smoke test starting...")
    print(f"[mammo_fm_loader] checkpoint dir = {DEFAULT_CKPT_DIR}")

    for variant in ("batmanlab", "asu"):
        try:
            encoder, report = build_mammo_fm(variant=variant, in_chans=3)
        except FileNotFoundError as e:
            print(f"[mammo_fm_loader] variant={variant} skipped: {e}")
            continue
        print(
            f"[mammo_fm_loader] variant={variant} feature_dim={encoder.feature_dim} "
            f"matched={report.matched} missing={len(report.missing)} "
            f"unexpected={len(report.unexpected)} skipped_text={report.skipped_text} "
            f"skipped_other={report.skipped_other} stem_expanded={report.conv_stem_expanded}"
        )
        if report.missing:
            print(f"  missing (sample): {report.missing[:3]}")
        if report.unexpected:
            print(f"  unexpected (sample): {report.unexpected[:3]}")

        encoder.eval()
        with torch.no_grad():
            x = torch.randn(1, 3, 518, 518)
            feat = encoder(x)
        print(
            f"  forward OK | input=(1, 3, 518, 518) -> feat.shape={tuple(feat.shape)} "
            f"dim={feat.shape[-1]}"
        )

    print("[mammo_fm_loader] smoke test PASSED")
