#!/usr/bin/env bash
# pull_results.sh - rsync server runs/ back to M5 Pro for analysis.
#
# Required env vars:
#   PAPER03_SERVER_USER, PAPER03_SERVER_HOST, [PAPER03_SERVER_PORT=22]
#   PAPER03_SERVER_REPO_DIR
#
# Usage:
#   bash deploy/pull_results.sh
#   bash deploy/pull_results.sh --dry-run
#   bash deploy/pull_results.sh --run cbis_mammoclip_daf_seed42

set -euo pipefail

LOCAL_REPO="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_USER="${PAPER03_SERVER_USER:?Set PAPER03_SERVER_USER}"
SERVER_HOST="${PAPER03_SERVER_HOST:?Set PAPER03_SERVER_HOST}"
SERVER_PORT="${PAPER03_SERVER_PORT:-22}"
SERVER_REPO_DIR="${PAPER03_SERVER_REPO_DIR:?Set PAPER03_SERVER_REPO_DIR}"

DRY_RUN=""
RUN_FILTER=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN="--dry-run -v" ;;
        --run) shift; RUN_FILTER="${1:-}" ;;
        --run=*) RUN_FILTER="${arg#--run=}" ;;
    esac
done

LOCAL_RUNS="$LOCAL_REPO/training/runs"
SERVER_RUNS="$SERVER_REPO_DIR/training/runs"

mkdir -p "$LOCAL_RUNS"

if [ -n "$RUN_FILTER" ]; then
    SRC="$SERVER_USER@$SERVER_HOST:$SERVER_RUNS/$RUN_FILTER/"
    DST="$LOCAL_RUNS/$RUN_FILTER/"
    mkdir -p "$DST"
else
    SRC="$SERVER_USER@$SERVER_HOST:$SERVER_RUNS/"
    DST="$LOCAL_RUNS/"
fi

echo "=========================================="
echo "Pull results: $SRC -> $DST"
echo "=========================================="

# Sync but skip the heavy `tb/` (TensorBoard) folder unless explicitly requested.
RSYNC_OPTS=(-avz --update --partial --info=progress2 \
            --exclude="tb/" \
            -e "ssh -p $SERVER_PORT" $DRY_RUN)

rsync "${RSYNC_OPTS[@]}" "$SRC" "$DST"

echo ""
echo "=========================================="
echo "Pull complete."
echo "Run eval on a checkpoint:"
echo "    cd training"
echo "    python eval.py --checkpoint runs/<run>/best.pt --manifest <val.csv> ..."
echo "=========================================="
