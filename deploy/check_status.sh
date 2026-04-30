#!/usr/bin/env bash
# check_status.sh — Status of a detached paper-03 training run
# Owner: 🔬 Pod (Research Lead, BU3)
#
# Usage:
#   bash deploy/check_status.sh <output_dir>
#
# Notes:
#   - Each PowerShell `if` statement is kept on a SINGLE LINE. PS read from
#     SSH stdin can't reliably parse multi-line if-blocks; one-line per
#     statement is the safe pattern.

set -euo pipefail

SERVER_USER="${PAPER03_SERVER_USER:?Set PAPER03_SERVER_USER}"
SERVER_HOST="${PAPER03_SERVER_HOST:?Set PAPER03_SERVER_HOST}"
SERVER_PORT="${PAPER03_SERVER_PORT:-22}"
SERVER_REPO_DIR="${PAPER03_SERVER_REPO_DIR:?Set PAPER03_SERVER_REPO_DIR}"

OUTPUT_DIR="${1:?Pass <output_dir> as the first argument}"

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

STDOUT_LOG="${OUTPUT_DIR_WIN}\\train.log"
STDERR_LOG="${OUTPUT_DIR_WIN}\\train.err.log"
PID_FILE="${OUTPUT_DIR_WIN}\\train.pid"
METRICS="${OUTPUT_DIR_WIN}\\metrics.json"
BEST_PT="${OUTPUT_DIR_WIN}\\best.pt"

ssh -p "$SERVER_PORT" -o ConnectTimeout=15 "${SERVER_USER}@${SERVER_HOST}" \
    "powershell -NoProfile -ExecutionPolicy Bypass -Command -" <<PS
if (Test-Path '${PID_FILE}') { \$p = (Get-Content '${PID_FILE}' | Select -First 1).Trim(); \$proc = Get-Process -Id \$p -EA SilentlyContinue; if (\$proc) { Write-Host ("STATUS=RUNNING PID=" + \$p + " name=" + \$proc.ProcessName) } else { Write-Host ("STATUS=DONE_OR_DEAD PID=" + \$p + " (cmd no longer running)") } } else { Write-Host "STATUS=NO_PID_FILE" }
if (Test-Path '${METRICS}') { Write-Host 'metrics.json: PRESENT (run completed)' } else { Write-Host 'metrics.json: not yet' }
if (Test-Path '${BEST_PT}') { Write-Host 'best.pt: PRESENT' } else { Write-Host 'best.pt: not yet' }
Write-Host '--- last 25 lines of train.log ---'
if (Test-Path '${STDOUT_LOG}') { Get-Content '${STDOUT_LOG}' -Tail 25 } else { Write-Host '(no train.log yet)' }
Write-Host '--- last 5 lines of train.err.log ---'
if (Test-Path '${STDERR_LOG}') { Get-Content '${STDERR_LOG}' -Tail 5 } else { Write-Host '(no train.err.log yet)' }
PS
