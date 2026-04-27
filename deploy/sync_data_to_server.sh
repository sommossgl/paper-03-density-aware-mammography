#!/usr/bin/env bash
# sync_data_to_server.sh - rsync local datasets and weights to the server
# Run on the M5 Pro. Re-runnable; uses --update to skip files already in sync.
#
# Required env vars:
#   PAPER03_SERVER_USER, PAPER03_SERVER_HOST, [PAPER03_SERVER_PORT=22]
#   PAPER03_SERVER_DATA_DIR, [PAPER03_SERVER_REPO_DIR]
#
# Usage:
#   bash deploy/sync_data_to_server.sh
#   bash deploy/sync_data_to_server.sh --dry-run
#   bash deploy/sync_data_to_server.sh --only weights

set -euo pipefail

LOCAL_REPO="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_USER="${PAPER03_SERVER_USER:?Set PAPER03_SERVER_USER}"
SERVER_HOST="${PAPER03_SERVER_HOST:?Set PAPER03_SERVER_HOST}"
SERVER_PORT="${PAPER03_SERVER_PORT:-22}"
SERVER_DATA_DIR="${PAPER03_SERVER_DATA_DIR:?Set PAPER03_SERVER_DATA_DIR}"
SERVER_REPO_DIR="${PAPER03_SERVER_REPO_DIR:-/home/$SERVER_USER/paper-03}"

DRY_RUN=""
ONLY=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN="--dry-run -v" ;;
        --only) shift; ONLY="${1:-}" ;;
        --only=*) ONLY="${arg#--only=}" ;;
    esac
done

RSYNC_OPTS=(-avz --update --partial --info=progress2 \
            -e "ssh -p $SERVER_PORT" $DRY_RUN)

echo "=========================================="
echo "Sync local -> $SERVER_USER@$SERVER_HOST:$SERVER_DATA_DIR"
echo "Repo (code, configs): $SERVER_REPO_DIR"
echo "Options: only=${ONLY:-all}, dry_run=${DRY_RUN:-no}"
echo "=========================================="

sync_dir() {
    local label="$1"
    local src="$2"
    local dst="$3"
    if [ -n "$ONLY" ] && [ "$ONLY" != "$label" ]; then
        echo "Skip ($label, only=$ONLY)"
        return 0
    fi
    if [ ! -d "$src" ]; then
        echo "Skip ($label): $src not found"
        return 0
    fi
    echo ""
    echo "--- Syncing $label ---"
    echo "    src: $src"
    echo "    dst: $dst"
    ssh -p "$SERVER_PORT" "$SERVER_USER@$SERVER_HOST" "mkdir -p $dst"
    rsync "${RSYNC_OPTS[@]}" "$src/" "$SERVER_USER@$SERVER_HOST:$dst/"
}

# Pretrained weights (~8 GB)
sync_dir weights \
    "$LOCAL_REPO/training/pretrained_weights" \
    "$SERVER_REPO_DIR/training/pretrained_weights"

# Cached preprocessed numpy (~5 GB CMMD, will grow with CBIS)
sync_dir cache \
    "$LOCAL_REPO/data/processed/preproc_cache" \
    "$SERVER_DATA_DIR/processed/preproc_cache"

# Manifests, splits, and labels (small)
sync_dir manifests \
    "$LOCAL_REPO/data/processed" \
    "$SERVER_DATA_DIR/processed"

# Raw DICOM (LARGE: 23 GB CMMD + 163 GB CBIS-DDSM = ~186 GB)
sync_dir raw \
    "$LOCAL_REPO/data/raw" \
    "$SERVER_DATA_DIR/raw"

# Configs and any other code that may have changed since last git pull
sync_dir configs \
    "$LOCAL_REPO/training/configs" \
    "$SERVER_REPO_DIR/training/configs"

echo ""
echo "=========================================="
echo "Sync complete."
echo "Verify on the server:"
echo "    ssh -p $SERVER_PORT $SERVER_USER@$SERVER_HOST 'du -sh $SERVER_DATA_DIR/*'"
echo "=========================================="
