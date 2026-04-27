#!/usr/bin/env bash
# run_remote_training.sh - SSH-execute a finetune.py run on the server.
#
# Forwards all args to finetune.py on the server. Streams stdout/stderr to
# both the local terminal and a log file inside the run's output_dir.
#
# Required env vars:
#   PAPER03_SERVER_USER, PAPER03_SERVER_HOST, [PAPER03_SERVER_PORT=22]
#   PAPER03_SERVER_REPO_DIR
#
# Usage:
#   bash deploy/run_remote_training.sh \
#       --backbone mammo_clip --mammo_clip_variant b5 \
#       --manifest data/processed/cbis_baseline_train.csv \
#       --val_manifest data/processed/cbis_baseline_val.csv \
#       --epochs 30 --batch_size 32 --loss_type daf \
#       --output_dir runs/cbis_mammoclip_daf_seed42 --seed 42

set -euo pipefail

SERVER_USER="${PAPER03_SERVER_USER:?Set PAPER03_SERVER_USER}"
SERVER_HOST="${PAPER03_SERVER_HOST:?Set PAPER03_SERVER_HOST}"
SERVER_PORT="${PAPER03_SERVER_PORT:-22}"
SERVER_REPO_DIR="${PAPER03_SERVER_REPO_DIR:?Set PAPER03_SERVER_REPO_DIR}"
SERVER_VENV="${PAPER03_SERVER_VENV:-$SERVER_REPO_DIR/.venv}"

ARGS_JOINED="$*"

REMOTE_CMD="set -euo pipefail; \
cd $SERVER_REPO_DIR/training; \
source $SERVER_VENV/bin/activate 2>/dev/null || source $SERVER_VENV/Scripts/activate; \
python finetune.py $ARGS_JOINED"

echo "=========================================="
echo "Remote training: $SERVER_USER@$SERVER_HOST"
echo "Args: $ARGS_JOINED"
echo "=========================================="

ssh -p "$SERVER_PORT" -t "$SERVER_USER@$SERVER_HOST" "$REMOTE_CMD"

echo ""
echo "Run finished. Pull results:"
echo "    bash deploy/pull_results.sh"
