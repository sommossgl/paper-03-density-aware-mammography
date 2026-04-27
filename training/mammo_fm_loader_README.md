# mammo_fm_loader.py

Custom loader for the **batmanLab/Mammo-FM** preprint foundation model
weights. Mirrors the proven pattern in `mammo_clip_loader.py` because
Mammo-FM is built by the same authors and ships in the same `.tar` format.

## Why a custom loader

The HuggingFace artifact `batmanLab/Mammo-FM` is **not** a standard
`AutoModel` package. It contains:

| File | Purpose |
|---|---|
| `Mammo-FM_BatmanlabTrained_CLIP.tar` (~2.1 GB) | Weights, batmanLab training run |
| `Mammo-FM_ASU_Trained_CLIP.tar` (~2.1 GB) | Weights, ASU collaborator training run |
| `config.json` | Metadata only (no architecture spec) |

`AutoModel.from_pretrained("batmanLab/Mammo-FM")` therefore fails. We need to
load the `.tar` files directly, infer the architecture, strip the text tower
and CLIP projection heads, and return a clean vision-only `nn.Module`.

## Inferred architecture

The Mammo-FM preprint code has not been released as of 2026-04. Architecture
is inferred from the following evidence:

1. Filenames end in `_CLIP.tar` and the HF config tags include `mammo-clip`
   plus `vision-language` (`config.json` declares
   `task: image-text-alignment`).
2. The Mammo-FM preprint (arXiv 2512.00198) describes a dual-encoder
   vision-language model, mirroring CLIP architecture.
3. Same authors as Mammo-CLIP (batmanLab / Batmanghelich). The Mammo-CLIP
   public release uses `timm.create_model("tf_efficientnet_b5_ns",
   in_chans=1)` for its vision tower and saves checkpoints with
   `state_dict["model"]["image_encoder.model.*"]` keys.
4. Checkpoint size (~2 GB) is consistent with an EfficientNet-B5 vision
   tower plus a transformer text tower.

We therefore default the loader to:

- Backbone: `tf_efficientnet_b5_ns` (timm)
- Native input: 1-channel grayscale at 1520x1520 (configurable)
- State-dict prefix: `image_encoder.` outer, `model.` inner
- Pooled feature dimension: **2048**

The loader auto-detects the prefix actually present in the checkpoint and
falls back gracefully if a future release uses `vision_model.`, `visual.`,
`image_model.`, or `vision_encoder.` instead.

## Input size

| Setting | Value | Source |
|---|---|---|
| Pretraining native (assumed) | 1520 x 912 (HxW) | Mammo-CLIP YAML reused |
| Loader recommended square | 1520 x 1520 | `RECOMMENDED_SQUARE_SIZE` |
| Channels (default) | 3 | `in_chans=3`, conv_stem expanded |
| Channels (native pretrain) | 1 | pass `in_chans=1` to keep stem unchanged |
| Normalization (single-channel) | mean=0.3089, std=0.2505 | `MAMMO_FM_NORMALIZATION` |

If the Mammo-FM preprint specifies a different native resolution, override
at the `_mammo_fm_backbone` call site in `finetune.py` (the
`recommended_size` field of the returned `BackboneOutput`).

## Weight mapping

The loader walks each checkpoint key through:

```
raw key                          -> action
---------------------------------------------------------------
"image_encoder.model.conv_stem.weight"    -> kept (channel-expanded if in_chans=3)
"image_encoder.model.blocks.0.0.conv_pw.weight"  -> kept
"image_encoder.pool.*"                    -> dropped (CLIP pool head)
"image_encoder.fc.*"                      -> dropped (CLIP scalar head)
"image_projection.*"                      -> dropped (CLIP projection)
"text_encoder.*"                          -> dropped (text tower)
"text_projection.*"                       -> dropped
"logit_scale" / "temperature"             -> dropped
"module.*" prefix                         -> stripped (DDP artifact)
```

The `conv_stem.weight` channel expansion uses the standard CLIP/torchvision
recipe: replicate the single-channel kernel across N input channels and
divide by N to keep activation magnitudes near the pretrained regime.

## Quick start

### Direct use

```python
from mammo_fm_loader import build_mammo_fm

encoder, report = build_mammo_fm(variant="batmanlab", in_chans=3)
print(encoder.feature_dim)     # 2048

import torch
x = torch.randn(1, 3, 256, 256)
encoder.eval()
with torch.no_grad():
    feat = encoder(x)          # (1, 2048)
```

### Through finetune.py

```bash
# Smoke-test the BU3 fine-tuning pipeline with Mammo-FM (real weights)
python3 finetune.py --backbone mammo_fm --mammo_fm_variant batmanlab \
    --smoke_test --epochs 1 --batch_size 4 --output_dir /tmp/finetune_mammo_fm

# Switch to the ASU-trained variant
python3 finetune.py --backbone mammo_fm --mammo_fm_variant asu \
    --manifest paper-03/data/cbis_train.csv \
    --val_manifest paper-03/data/cbis_val.csv \
    --epochs 50 --batch_size 32 --learning_rate 1e-4 \
    --output_dir runs/cbis_mammo_fm_seed42

# Provide an out-of-tree checkpoint
python3 finetune.py --backbone mammo_fm \
    --mammo_fm_checkpoint /path/to/Mammo-FM_BatmanlabTrained_CLIP.tar
```

### Smoke test (loader-only)

```bash
cd papers/paper-03/training
python3 mammo_fm_loader.py                  # batmanlab variant
python3 mammo_fm_loader.py --variant asu    # ASU variant
```

Expected output:

```
[mammo_fm_loader] smoke test starting...
[mammo_fm_loader] checkpoint dir = .../pretrained_weights/batmanLab__Mammo-FM
[mammo_fm_loader] variant=batmanlab timm=tf_efficientnet_b5_ns feature_dim=2048 \
    matched=N skipped_text=M skipped_other=K missing=... unexpected=... \
    prefix=image_encoder. stem_expanded=True
[mammo_fm_loader] forward OK | input=(1, 3, 256, 256) -> feat.shape=(1, 2048) dim=2048
[mammo_fm_loader] smoke test PASS
```

## Caveats and known unknowns

1. **Architecture inference is not officially confirmed.** The Mammo-FM
   preprint code repository was not public when this loader was written.
   The EfficientNet-B5 default is the most defensible inference given the
   shared lab and matching checkpoint size, but if the actual Mammo-FM
   release uses ViT or a different backbone family, the load report will
   show `matched << len(mapped)` and the warning
   `only X/Y mapped keys matched the timm backbone` will fire. In that case,
   inspect the unexpected-keys list and override `timm_name` at the
   `build_mammo_fm` call site.
2. **Pretraining input resolution is assumed to be 1520x1520.** If the
   preprint specifies otherwise (e.g., 518x518 or 1024x1024), update
   `RECOMMENDED_SQUARE_SIZE` in `mammo_fm_loader.py` and the recommended
   size will flow through to the dataset's resize transform automatically.
3. **Normalization stats are inherited from Mammo-CLIP.** The single-channel
   `mean=0.3089, std=0.2505` values come from the Mammo-CLIP upstream YAML.
   Mammo-FM may use different stats. If the released code reveals different
   values, update `MAMMO_FM_NORMALIZATION`.
4. **The two trained variants (`batmanlab` vs `asu`) are interchangeable at
   the architecture level.** They differ only in the pretraining cohort.
   The default is `batmanlab` because the larger collaborator name suggests
   the primary release; `asu` is the alternate.
5. **Strict load is disabled by default.** Q1 reviewers may want to see a
   strict-load run to confirm full weight transfer. Use `strict=True` on
   `build_mammo_fm` to force this; current expectation is that some text-side
   keys will be unexpected (intentionally dropped) which would block strict.
6. **No verification of pretraining-data overlap with downstream eval sets.**
   Per `methods_v1.md` section 3.4, this audit is needed at M2 before any
   contamination claim can be made for cross-population generalization
   (CBIS-DDSM, CMMD, RSNA).

## File layout

```
papers/paper-03/training/
├── mammo_fm_loader.py             # this loader
├── mammo_fm_loader_README.md      # this README
├── pretrained_weights/
│   └── batmanLab__Mammo-FM/
│       ├── Mammo-FM_BatmanlabTrained_CLIP.tar
│       ├── Mammo-FM_ASU_Trained_CLIP.tar
│       └── config.json
└── finetune.py                    # consumes via build_backbone(name="mammo_fm")
```

## Public API

| Symbol | Type | Purpose |
|---|---|---|
| `build_mammo_fm(variant, ...)` | function | Construct encoder + load weights |
| `MammoFMVisionEncoder` | nn.Module | Wrapper exposing `forward(x) -> features` |
| `LoadReport` | dataclass | Mapping diagnostics returned by the loader |
| `load_mammo_fm_weights(...)` | function | Lower-level state-dict mapping |
| `CHECKPOINT_FILES` | dict | variant -> filename mapping |
| `DEFAULT_CKPT_DIR` | Path | Default checkpoint search path |
| `RECOMMENDED_SQUARE_SIZE` | int | Recommended training input size |
| `MAMMO_FM_NORMALIZATION` | dict | Default mean/std for grayscale |
| `DEFAULT_TIMM_NAME` | str | `tf_efficientnet_b5_ns` |

## Open questions for upstream

These are tracked for follow-up with the Mammo-FM authors when their code
release lands:

1. Confirm vision tower is `tf_efficientnet_b5_ns` or specify the timm name.
2. Confirm pretraining input geometry (HxW, channels, normalization).
3. Confirm state-dict layout including any nesting beyond
   `image_encoder.model.*`.
4. Confirm whether ASU and batmanLab variants share the architecture spec or
   diverge.
5. Whether to use the projection head or raw image-encoder features for
   downstream tasks (we use raw features following Mammo-CLIP convention).
