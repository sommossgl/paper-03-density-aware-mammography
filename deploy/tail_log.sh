#!/usr/bin/env bash
# tail_log.sh — Live tail train.log of a detached paper-03 run.
# Owner: 🔬 Pod (Research Lead, BU3)
#
# Usage:
#   bash deploy/tail_log.sh <output_dir>
#
# Ctrl-C to stop tailing. The training process keeps running on the server.

set -euo pipefail

SERVER_USER="${PAPER03_SERVER_USER:?Set PAPER03_SERVER_USER}"
SERVER_HOST="${PAPER03_SERVER_HOST:?Set PAPER03_SERVER_HOST}"
SERVER_PORT="${PAPER03_SERVER_PORT:-22}"
SERVER_REPO_DIR="${PAPER03_SERVER_REPO_DIR:?Set PAPER03_SERVER_REPO_DIR}"

OUTPUT_DIR="${1:?Pass <output_dir> as the first argument}"
LOG_KIND="${2:-stdout}"   # stdout | stderr

posix_to_win() {
    # shellcheck disable=SC2001
    echo "$1" | sed -e 's|^/c/|C:\\|' -e 's|^/d/|D:\\|' -e 's|/|\\|g'
}

SERVER_REPO_WIN=$(posix_to_win "$SERVER_REPO_DIR")
SERVER_TRAIN_DIR="${SERVER_REPO_WIN}\\training"
case "$OUTPUT_DIR" in
    /*)  OUTPUT_DIR_WIN=$(posix_to_win "$OUTPUT_DIR") ;;
    *)   # shellcheck disable=SC2001
         OUTPUT_DIR_WIN="${SERVER_TRAIN_DIR}\\$(echo "$OUTPUT_DIR" | sed 's|/|\\|g')" ;;
esac

case "$LOG_KIND" in
    stdout) LOG_FILE="${OUTPUT_DIR_WIN}\\train.log" ;;
    stderr) LOG_FILE="${OUTPUT_DIR_WIN}\\train.err.log" ;;
    *) echo "ERROR: log kind must be 'stdout' or 'stderr', got: $LOG_KIND" >&2; exit 2 ;;
esac

echo "🔬 Pod — tailing ${LOG_KIND}: ${LOG_FILE}"
echo "(Ctrl-C stops tail. Training keeps running on server.)"
echo "----"

ssh -p "$SERVER_PORT" -o ServerAliveInterval=20 "${SERVER_USER}@${SERVER_HOST}" \
    "powershell -NoProfile -ExecutionPolicy Bypass -Command \"Get-Content '${LOG_FILE}' -Tail 50 -Wait\""
