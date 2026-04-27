"""
Master sweep dispatcher for paper-03 ablation YAML configs.

Reads any of the configs/*.yaml files in this folder and emits a list of
``python finetune.py ...`` commands that you can pipe into a shell. Each
emitted command embeds backbone, fold, seed, and the rest of the
overrides resolved from the YAML hierarchy.

Usage
-----
    # Dry run, print all commands for one ablation
    python configs/dispatch.py configs/a1_backbones.yaml

    # Pipe into xargs for sequential execution
    python configs/dispatch.py configs/a1_backbones.yaml | xargs -I {} -P 1 sh -c '{}'

    # GNU parallel, 4-way concurrent (one per A100 in the cluster)
    python configs/dispatch.py configs/a1_backbones.yaml | parallel -j 4

    # Only emit a count + GPU-hour estimate, no commands
    python configs/dispatch.py configs/a1_backbones.yaml --summary

    # Full sweep across every YAML in the folder
    python configs/dispatch.py --all

Owner: Mossiinaja (Data Analyst, BU3).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "PyYAML is required. Install with `pip install pyyaml`."
    ) from exc


CONFIGS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = CONFIGS_DIR.parent


# Single-A100 wall-time estimates (hours per cell). Calibrated from
# pilot smoke runs; refine after the first real fold completes.
PER_CELL_HOURS = {
    "resnet50_1024": 0.6,
    "resnet50_518": 0.4,
    "dinov2_b14_518": 1.0,
    "rad_dino_518": 1.0,
    "mammo_clip_518": 1.2,
    "mammo_clip_1024": 2.0,
    "mammo_fm_518": 1.2,
    "mammo_dino_1024": 1.2,
    "linprobe_518": 0.4,
}


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    inherit = cfg.get("inherit")
    if inherit:
        parent_path = (path.parent / inherit).resolve()
        parent = _load_yaml(parent_path)
        merged = _deep_merge(parent, cfg)
        return merged
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k == "inherit":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _flatten(d: dict, prefix: str = "") -> dict:
    """Flatten nested dict to dot-keyed dict, leaves only."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


# Mapping from YAML dotpath to finetune.py CLI flag.
DOTPATH_TO_CLI = {
    "defaults.dataset": "--dataset",
    "defaults.mode": "--mode",
    "defaults.target_size": "--target_size",
    "defaults.image_dir": "--image_dir",
    "defaults.manifest": "--manifest",
    "defaults.val_manifest": "--val_manifest",
    "defaults.require_density": "--require_density",
    "defaults.clahe": "--clahe",
    "training.epochs": "--epochs",
    "training.warmup_epochs": "--warmup_epochs",
    "training.batch_size": "--batch_size",
    "training.learning_rate": "--learning_rate",
    "training.min_lr": "--min_lr",
    "training.weight_decay": "--weight_decay",
    "training.loss_type": "--loss_type",
    "training.focal_alpha": "--focal_alpha",
    "training.focal_gamma": "--focal_gamma",
    "training.aux_weight": "--aux_weight",
    "training.early_stop_patience": "--early_stop_patience",
    "training.num_workers": "--num_workers",
    "training.no_amp": "--no_amp",
    "model.backbone": "--backbone",
    "model.freeze_backbone": "--freeze_backbone",
    "model.use_density_head": "--use_density_head",
    "model.mammo_clip_variant": "--mammo_clip_variant",
    "model.mammo_clip_in_chans": "--mammo_clip_in_chans",
    "model.mammo_fm_variant": "--mammo_fm_variant",
    "model.mammo_fm_in_chans": "--mammo_fm_in_chans",
    "logging.log_every": "--log_every",
}

BOOL_FLAGS = {
    "--require_density",
    "--clahe",
    "--no_amp",
    "--freeze_backbone",
    "--use_density_head",
}


def _to_cli(flat: dict[str, Any]) -> list[str]:
    args: list[str] = []
    for dotpath, value in flat.items():
        flag = DOTPATH_TO_CLI.get(dotpath)
        if flag is None:
            continue
        if value is None:
            continue
        if flag in BOOL_FLAGS:
            if bool(value):
                args.append(flag)
        else:
            args.extend([flag, str(value)])
    return args


def _per_cell_hours(merged_run: dict) -> float:
    backbone = merged_run.get("model.backbone", "resnet50")
    target_size = int(merged_run.get("defaults.target_size", 1024))
    freeze = bool(merged_run.get("model.freeze_backbone", False))
    if freeze:
        return PER_CELL_HOURS["linprobe_518"]
    key = f"{backbone}_{target_size}"
    if key in PER_CELL_HOURS:
        return PER_CELL_HOURS[key]
    # Fallback: pick closest known.
    if backbone == "mammo_clip":
        return PER_CELL_HOURS["mammo_clip_518"]
    return PER_CELL_HOURS.get(f"{backbone}_1024", 1.0)


def _expand_runs(cfg: dict) -> list[dict]:
    """Return one merged dict per (run_row, fold, seed, lambda...) cell."""
    base_flat = _flatten(
        {k: v for k, v in cfg.items() if k not in {"runs", "ablation", "inherit",
                                                     "ablation_seeds", "cv_folds",
                                                     "aux_weight_grid",
                                                     "resolution_grid"}}
    )

    seeds = cfg.get("ablation_seeds", [42])
    folds_global = int(cfg.get("cv_folds", 1))
    aux_grid = cfg.get("aux_weight_grid")
    res_grid = cfg.get("resolution_grid")

    cells: list[dict] = []
    for run in cfg.get("runs", []):
        run_id = run.get("id", "run")
        # Per-run override (anything except 'id' and 'notes' and 'gated_on_release')
        run_overrides = {
            k: v for k, v in run.items()
            if k not in {"id", "notes", "gated_on_release"}
        }
        merged = dict(base_flat)
        merged.update(run_overrides)

        # Fold count: a row may override cv_folds via ablation.fixed,
        # but our flatten already caught that. Default to global.
        local_folds = int(merged.get("cv_folds", folds_global))

        # Decide whether to multiply by aux_weight_grid or resolution_grid.
        sweep_dim: list[tuple[str, Any]] = [(None, None)]
        if aux_grid is not None and merged.get("training.loss_type") == "daf":
            sweep_dim = [("training.aux_weight", lam) for lam in aux_grid]

        for fold in range(local_folds):
            for seed in seeds:
                for sweep_key, sweep_val in sweep_dim:
                    cell = dict(merged)
                    if sweep_key is not None:
                        cell[sweep_key] = sweep_val
                    cell["__id__"] = run_id
                    cell["__fold__"] = fold
                    cell["__seed__"] = seed
                    cell["__sweep__"] = (sweep_key, sweep_val)
                    cells.append(cell)
    return cells


def _output_dir(ablation_name: str, cell: dict) -> str:
    parts = [
        f"runs/{ablation_name}",
        cell["__id__"],
        f"fold{cell['__fold__']}_seed{cell['__seed__']}",
    ]
    sweep_key, sweep_val = cell.get("__sweep__", (None, None))
    if sweep_key is not None:
        suffix = sweep_key.split(".")[-1]
        parts[-1] = parts[-1] + f"_{suffix}{sweep_val}"
    return "/".join(parts)


def _emit_command(cell: dict, ablation_name: str) -> str:
    cli = _to_cli({k: v for k, v in cell.items()
                   if not k.startswith("__")})
    out_dir = _output_dir(ablation_name, cell)
    cli.extend(["--output_dir", out_dir])
    cli.extend(["--seed", str(cell["__seed__"])])
    cli.extend(["--fold", str(cell["__fold__"])])
    cmd = "python " + str(TRAINING_DIR / "finetune.py") + " " + " ".join(cli)
    return cmd


def dispatch(yaml_path: Path, summary_only: bool = False) -> tuple[list[str], float]:
    cfg = _load_yaml(yaml_path)
    ablation_name = cfg.get("ablation", {}).get("name", yaml_path.stem)
    cells = _expand_runs(cfg)
    commands = [_emit_command(c, ablation_name) for c in cells]
    total_hours = sum(_per_cell_hours(c) for c in cells)

    if not summary_only:
        for cmd in commands:
            print(cmd)
    print(
        f"# {ablation_name}: {len(commands)} runs, "
        f"~{total_hours:.0f} GPU-hours single-A100 wall, "
        f"~{total_hours / 4.0:.1f} cluster-hours on 4xA100, "
        f"~${total_hours * 1.89:.0f} at $1.89/hr.",
        file=sys.stderr,
    )
    return commands, total_hours


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yaml_path", nargs="?", help="Path to ablation YAML")
    parser.add_argument("--all", action="store_true",
                        help="Dispatch every a*.yaml + cross_population.yaml in this folder")
    parser.add_argument("--summary", action="store_true",
                        help="Print only run-count and GPU-hour estimate, no commands")
    args = parser.parse_args()

    if args.all:
        targets = sorted(
            list(CONFIGS_DIR.glob("a*.yaml"))
            + list(CONFIGS_DIR.glob("cross_population.yaml"))
        )
        grand_total = 0.0
        grand_runs = 0
        for t in targets:
            commands, hours = dispatch(t, summary_only=args.summary)
            grand_total += hours
            grand_runs += len(commands)
        print(
            f"# === GRAND TOTAL: {grand_runs} runs, "
            f"~{grand_total:.0f} GPU-hours, "
            f"~{grand_total / 4.0:.1f} cluster-hours on 4xA100, "
            f"~${grand_total * 1.89:.0f} at $1.89/hr ===",
            file=sys.stderr,
        )
        return

    if args.yaml_path is None:
        parser.print_help()
        sys.exit(1)

    dispatch(Path(args.yaml_path), summary_only=args.summary)


if __name__ == "__main__":
    main()
