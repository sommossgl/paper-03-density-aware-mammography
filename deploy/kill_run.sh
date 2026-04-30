#!/usr/bin/env bash
# kill_run.sh — Stop a detached paper-03 training run.
# Owner: 🔬 Pod (Research Lead, BU3)
#
# Reads <output_dir>\train.pid (cmd's PID, parent of python) and runs
# `taskkill /F /T /PID <pid>` to force-kill cmd plus the entire process tree
# (the python child too).
#
# Usage:
#   bash deploy/kill_run.sh <output_dir>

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

PID_FILE="${OUTPUT_DIR_WIN}\\train.pid"

echo "🔬 Pod — kill request for run at ${OUTPUT_DIR_WIN}"
echo "Reading PID from: ${PID_FILE}"
echo "----"

ssh -p "$SERVER_PORT" -o ConnectTimeout=15 "${SERVER_USER}@${SERVER_HOST}" \
    "powershell -NoProfile -ExecutionPolicy Bypass -Command -" <<PS
if (-not (Test-Path '${PID_FILE}')) { Write-Host 'NO_PID_FILE — nothing to kill'; exit 1 }
\$p = (Get-Content '${PID_FILE}' | Select -First 1).Trim()
\$proc = Get-Process -Id \$p -EA SilentlyContinue
if (-not \$proc) { Write-Host ('ALREADY_GONE PID=' + \$p); exit 0 }
Write-Host ('STOPPING PID=' + \$p + ' name=' + \$proc.ProcessName + ' — taskkill /F /T (kills python child too)')
& taskkill /F /T /PID \$p 2>&1 | Out-Host
Start-Sleep -Seconds 2
\$still = Get-Process -Id \$p -EA SilentlyContinue
if (\$still) { Write-Host ('FAILED PID=' + \$p + ' still alive'); exit 2 } else { Write-Host ('STOPPED PID=' + \$p) }
PS
