# Mammo-CLIP Loader

Custom loader for the `shawn24/Mammo-CLIP` foundation model. The public release
on HuggingFace is **not** a standard `AutoModel` package, so we ship a small
loader that reads the PyTorch `.tar` checkpoint and rebuilds a vision-only
encoder.

## Files

| File | Purpose |
|---|---|
| `mammo_clip_loader.py` | Standalone module with `MammoCLIPVisionEncoder`, `build_mammo_clip`, and `load_mammo_clip_weights` |
| `finetune.py` | Hook in `_mammo_clip_backbone` so `--backbone mammo_clip` works end to end |

## Architecture

Confirmed against the upstream code at
`batmanlab/Mammo-CLIP/src/codebase/breastclip/model/modules/image_encoder.py`:

| Variant | timm name | Pretrain in_chans | feature_dim |
|---|---|---:|---:|
| B2 | `tf_efficientnet_b2_ns` | 1 (grayscale) | 1408 |
| B5 | `tf_efficientnet_b5_ns` | 1 (grayscale) | 2048 |

Both are EfficientNet NoisyStudent backbones. The upstream wrapper class
`EfficientNet_Mammo` adds GeM pooling and a 1-dim FC projection on top; we
discard those for downstream classification and use timm's
`global_pool="avg"` instead.

## Input geometry

Pretraining used **1520 H x 912 W** at single-channel (grayscale). Single-channel
normalization stats from `pre_train_b5_clip.yaml`:

```
mean = 0.3089279
std  = 0.25053555408335154
```

These are exposed as `mammo_clip_loader.MAMMO_CLIP_NORMALIZATION` for the
dataset pipeline. The `BackboneOutput.recommended_size` returned to
`finetune.py` is **1520** (square crop), which downstream code can override
via `--target_size`.

## Channel handling (the one trade-off)

The pretraining pipeline used 1-channel inputs, but the rest of the paper-03
training stack assumes 3-channel tensors. Two options:

1. `--mammo_clip_in_chans 1`: keep the native grayscale stem. Requires the
   dataloader to emit (B, 1, H, W). Bit-identical to the original recipe.
2. `--mammo_clip_in_chans 3` *(default)*: expand the conv_stem to 3 channels.
   The pretrained 1-channel kernel is replicated across the 3 input channels
   and divided by 3, matching the standard CLIP / torchvision recipe for
   re-targeting a grayscale-pretrained encoder onto RGB inputs. Activations
   are preserved when the 3 channels carry the same grayscale signal (the
   case in our preprocessing pipeline).

The expansion is logged as `stem_expanded=True` so it is auditable.

## Weight mapping

The checkpoint file (e.g. `b5-model-best-epoch-7.tar`) is a pickled `dict`:

```
{
  "model":  state_dict,        # full CLIP state_dict
  "config": dict,              # the YAML used to train
  "epoch":  int,
  ...
}
```

Keys inside `state_dict` are namespaced. We:

1. Strip an optional `module.` DDP prefix.
2. Keep only keys starting with `image_encoder.` and strip that prefix.
3. Drop sub-keys for `pool.*` and `fc.*` (CLIP-side projection, not used).
4. Pass the remainder (which then starts with `model.`, the inner timm net) to
   `load_state_dict(strict=False)`.

`text_encoder.*` and `text_projection.*` keys are skipped silently and counted
in the load report.

## Smoke test

```bash
cd papers/paper-03/training
python3 mammo_clip_loader.py
```

Expected output (B5, 3-channel, synthetic 256 x 256 input):

```
[mammo_clip_loader] variant=b5 feature_dim=2048 matched=<N> skipped_text=<M> stem_expanded=True
[mammo_clip_loader] forward OK | input=(1, 3, 256, 256) -> feat.shape=(1, 2048) dim=2048
[mammo_clip_loader] smoke test PASSED
```

> **Status of automated smoke test:** the loader was authored with the upstream
> source as the reference. The smoke test is wired in `mammo_clip_loader.py`
> (`if __name__ == "__main__"`), but the agent that wrote this code did not
> have permission to execute `python3` in the current sandbox. Run the command
> above on the dev box and confirm the printed `feat.shape=(1, 2048)` before
> locking the M2 ablation runs.

## Caveats

- **Architecture inferred from upstream source, not the .tar itself.** If the
  loader fails on the actual file, run `_inspect_mammo_clip.py` to dump the
  state_dict prefixes and adjust `IMAGE_ENCODER_PREFIX` / `INNER_MODEL_ATTR`
  accordingly.
- **Normalization is not ImageNet.** The dataset module must apply the
  Mammo-CLIP per-channel stats (or duplicate the single-channel stat across 3
  channels when feeding RGB tensors). Using ImageNet stats will degrade
  features.
- **Input resolution.** The encoder will run at any size that is a multiple of
  32 (EfficientNet stride). The MICCAI paper's pretraining geometry is
  1520 x 912; downstream finetune work in this repo typically uses square
  inputs in the 512 - 1520 range. Square 1520 is the closest match to
  pretraining and is the default `recommended_size`.
- **`pretrained_init`.** `build_mammo_clip(..., pretrained_init=True)` will
  pull ImageNet NoisyStudent weights into timm before the Mammo-CLIP overlay.
  Default is `False` (offline-safe; the overlay overwrites everything anyway).

## Citation

> Ghosh, S., Poynton, C., Visweswaran, S., Batmanghelich, K. (2024).
> Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency
> and Robustness in Mammography. *MICCAI 2024.*
