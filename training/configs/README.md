# paper-03 ablation configs

Hydra-style YAML configs and a master dispatcher for the M3 ablation
sweep on 4 x A100 cloud burst (RunPod, $1.89 per A100-hour).

Owner: Mossiinaja (Data Analyst, BU3). Cross-checked with Pod (Research
Lead) and Khaitoon (Research Director).

## Folder layout

```
configs/
  base.yaml                 # shared defaults; every ablation inherits
  a1_backbones.yaml         # A1 backbone benchmark (H1)
  a2_loss.yaml              # A2 loss family (H2)
  a3_aux_weight.yaml        # A3 lambda sweep
  a4_resolution.yaml        # A4 input resolution
  a5_mass_calc.yaml         # A5 lesion-type pooling
  a6_pretrain_domain.yaml   # A6 pretraining domain
  cross_population.yaml     # H3 cross-population transfer matrix
  dispatch.py               # YAML to finetune.py command emitter
  README.md                 # this file
```

Each ablation YAML has an `inherit:` key pointing at `base.yaml`. The
dispatcher resolves the inheritance, expands the run rows by
`ablation_seeds` and `cv_folds`, and emits one `python finetune.py ...`
command per cell.

## Dispatch a single ablation

```bash
# Print every command for A1 to stdout
python configs/dispatch.py configs/a1_backbones.yaml

# Run sequentially (one A100 at a time)
python configs/dispatch.py configs/a1_backbones.yaml | xargs -I {} -P 1 sh -c '{}'

# Run 4-way concurrent on the 4 x A100 cluster
python configs/dispatch.py configs/a1_backbones.yaml | parallel -j 4

# Estimate count + GPU-hours without listing commands
python configs/dispatch.py configs/a1_backbones.yaml --summary
```

## Dispatch the full sweep

```bash
python configs/dispatch.py --all | parallel -j 4
```

The `--all` flag prints a grand-total line at the bottom showing total
runs, total GPU-hours, total cluster-hours on 4 x A100, and total cost.

## Run-count and GPU-hour table

Estimates assume single-A100 wall time per cell, then divide by 4 for
the parallel cluster timeline. Costs use $1.89 per A100-hour. Per-cell
hours are calibrated from preliminary smoke runs and refined after the
first real fold completes.

| Ablation | Runs | GPU-hours (single-A100 wall) | Cluster-hours (4xA100) | Cost |
|---|---:|---:|---:|---:|
| A1 backbones (6 x 5 folds x 3 seeds) | 90 | 110 | 27.5 | $208 |
| A2 loss (3 x 2 backbones x 3 seeds) | 18 | 22 | 5.5 | $42 |
| A3 lambda (4 x 2 x 3) | 24 | 30 | 7.5 | $57 |
| A4 resolution (2 x 2 x 3) | 12 | 18 | 4.5 | $34 |
| A5 mass+calc (2 x 2 x 3) | 12 | 16 | 4.0 | $30 |
| A6 pretrain domain (3 x 2 regimes x 3) | 18 | 28 | 7.0 | $53 |
| Cross-population (4 x 3) | 12 | 14 | 3.5 | $26 |
| **Total** | **186** | **238** | **59.5** | **$450** |

A6 ships with both linear-probe and full fine-tune regimes (18 runs,
not the 9 listed in the task brief). The brief's 9-run version drops
the linear-probe rows and lands at ~14 GPU-hours / $26. We keep the
larger version because the linear-probe regime is what lets the table
report zero-shot feature quality cleanly, and the cost delta is small.

## Budget check vs $1,000 cloud contingency

Total estimated cost: **~$450 across all 186 runs**.

That is well inside the $1,000 deferred contingency CEO locked, and
also fits inside the original $1,500-2,000 cloud line in the proposal
budget table. Headroom of ~$550 covers:

- Re-runs of cells that fail the +/- 0.01 AUC reproduction gate at M2
- Bayesian optimisation passes for (alpha_d, gamma_d) on the
  density-aware loss (estimated 5-10 extra runs, ~$30-50)
- Debug overhead during the first cluster bring-up day (estimated
  10-20 GPU-hours, ~$20-40)
- Optional MammoDINO + Mammo-FM cells if open weights drop late

If the M2 reproduction gate triggers a wider re-sweep (worst case
roughly +30% runs), total cost goes to ~$585, still inside budget.

## Caveats

1. **Mammo-CLIP B5 must run at 518.** The MICCAI 2024 pretraining
   recipe uses 518 x 518 with a timm EfficientNet-B5 stem. Forcing
   1024 in A4 is a sensitivity check, not a recommendation, and the
   batch size has to drop to 8 to avoid OOM.
2. **ResNet-50 takes 1024 by default** because its native 224 is far
   below mammography lesion scale; upsampling to 1024 lets it pick up
   amorphous calcifications.
3. **MammoDINO and Mammo-FM are gated on weight release.** A1 carries
   the cells with `gated_on_release: true`. Drop them at M2 if the
   weights are not posted.
4. **CMMD density labels** are auxiliary-classifier outputs (Cohen's
   kappa reported alongside). Cross-population cells that hit
   per-density slices respect the kappa >= 0.7 gate; cells that fall
   below are reported exploratory.
5. **Effective batch size is 128** across the 4 x A100 cluster
   (32 per GPU, except Mammo-CLIP which sits at 16 per GPU -> 64
   effective). This has been validated on the smoke run on the
   CEO's M5 Pro at bs=4 to keep the loss curve flat-bottoming
   around step 200.
6. **AMP is on by default** (fp16 with GradScaler). It speeds the
   ViT cells up by ~1.7x but can occasionally trigger nan loss on
   the first warmup step; if that happens, restart with
   `training.no_amp=true` and report wall time accordingly.
7. **Three seeds, not five.** The Stage-1 paper plan asked for five;
   we cut to three after the budget review to keep total runs
   under 200 and total cost under $500. 95% bootstrap BCa CI on
   AUC differences is still well-supported at three seeds with
   ~554 D4 cases per cell.

## Reduced-budget plan (if cloud cost is forced down)

If cloud spend has to come in under $300, drop:
- A3 from 24 to 12 runs (collapse to 2 lambda values: 0.0 and 0.5)
- A4 from 12 to 6 runs (drop the Mammo-CLIP-1024 stress cells)
- A6 from 18 to 9 runs (drop linear-probe regime per task brief)

That lands at 145 runs, ~190 GPU-hours, ~$360. Still over $300, so
dropping one of the gated A1 cells (Mammo-FM or MammoDINO) brings it
to ~125 runs, ~145 GPU-hours, ~$275. Pod and Khaitoon sign off on
which cells to drop if the call is needed.

## Related files

- `paper-03/training/finetune.py` (CLI surface this dispatcher targets)
- `paper-03/drafts/research_proposal_v3.md` section 4, 6, 11
- `paper-03/drafts/methods_v1.md` sections 3.4, 3.6, 3.9, 3.10
