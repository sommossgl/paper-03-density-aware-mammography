#!/usr/bin/env bash
# run_remote_training_detached.sh — Lid-close-safe SSH launch for paper-03 finetune.py
#
# Owner: 🔬 Pod (Research Lead, BU3)
# Audited: 🎩 สเตฟาน (GM) 2026-04-30 — compliant with feedback_lid_close_safe_server_commands.md
# Replaces foreground run_remote_training.sh for any non-trivial training run.
#
# Behaviour:
#   - Calls Start-Process -WindowStyle Hidden on the Windows server with
#     redirected stdout/stderr to <output_dir>\train.log and train.err.log.
#   - Returns "LAUNCHED PID=<n>" within ~5 seconds, then SSH disconnects.
#   - CEO can close the MacBook lid and check progress later via check_status.sh.
#
# Required env vars:
#   PAPER03_SERVER_USER       (e.g. mather)
#   PAPER03_SERVER_HOST       (e.g. 100.108.145.58)
#   PAPER03_SERVER_PORT       (default 22)
#   PAPER03_SERVER_REPO_DIR   (POSIX path on Windows server, e.g. /c/paper-03)
#
# Usage:
#   bash deploy/run_remote_training_detached.sh \
#       --backbone mammo_clip --mammo_clip_variant b5 \
#       --manifest data/processed/cbis_baseline_train.csv \
#       --val_manifest data/processed/cbis_baseline_val.csv \
#       --epochs 30 --batch_size 8 --loss_type ce \
#       --output_dir runs/cbis_mammoclip_smoke_seed42 --seed 42
#
# Companion scripts (CEO can run from anywhere later):
#   deploy/check_status.sh <output_dir>   # running/done + tail 20 lines
#   deploy/tail_log.sh     <output_dir>   # live tail
#   deploy/kill_run.sh     <output_dir>   # Stop-Process -Force

set -euo pipefail

SERVER_USER="${PAPER03_SERVER_USER:?Set PAPER03_SERVER_USER}"
SERVER_HOST="${PAPER03_SERVER_HOST:?Set PAPER03_SERVER_HOST}"
SERVER_PORT="${PAPER03_SERVER_PORT:-22}"
SERVER_REPO_DIR="${PAPER03_SERVER_REPO_DIR:?Set PAPER03_SERVER_REPO_DIR (POSIX path, e.g. /c/paper-03)}"

# ---- POSIX -> Windows-native path (e.g. /c/paper-03 -> C:\paper-03)
posix_to_win() {
    # shellcheck disable=SC2001
    echo "$1" | sed -e 's|^/c/|C:\\|' -e 's|^/d/|D:\\|' -e 's|/|\\|g'
}

SERVER_REPO_WIN=$(posix_to_win "$SERVER_REPO_DIR")
SERVER_VENV_PY="${SERVER_REPO_WIN}\\.venv\\Scripts\\python.exe"
SERVER_TRAIN_DIR="${SERVER_REPO_WIN}\\training"

# ---- Parse --output_dir from args (logs are redirected inside it)
OUTPUT_DIR=""
PREV=""
for a in "$@"; do
    if [ "$PREV" = "--output_dir" ]; then
        OUTPUT_DIR="$a"
        break
    fi
    PREV="$a"
done

if [ -z "$OUTPUT_DIR" ]; then
    echo "ERROR: --output_dir is required so stdout/stderr can be redirected." >&2
    echo "       Example: --output_dir runs/cbis_mammoclip_smoke_seed42" >&2
    exit 2
fi

# Resolve OUTPUT_DIR to a Windows path. Relative paths are taken relative
# to the training/ directory on the server (matches existing convention).
case "$OUTPUT_DIR" in
    /*)  OUTPUT_DIR_WIN=$(posix_to_win "$OUTPUT_DIR") ;;
    *)   # shellcheck disable=SC2001
         OUTPUT_DIR_WIN="${SERVER_TRAIN_DIR}\\$(echo "$OUTPUT_DIR" | sed 's|/|\\|g')" ;;
esac

STDOUT_LOG="${OUTPUT_DIR_WIN}\\train.log"
STDERR_LOG="${OUTPUT_DIR_WIN}\\train.err.log"
PID_FILE="${OUTPUT_DIR_WIN}\\train.pid"
META_FILE="${OUTPUT_DIR_WIN}\\train.meta.json"

# ---- Build the .bat content that cmd will execute. Each arg is wrapped in
#      double quotes (safe for paths with spaces). cmd handles redirection.
#      Why .bat: PowerShell Start-Process cannot truly detach a child from the
#      OpenSSH job object (child dies when SSH disconnects). WMI Win32_Process.Create
#      with cmd /c <bat> launches outside the job and survives SSH disconnect.
PYTHON_LINE="\"${SERVER_VENV_PY}\" -u \"${SERVER_TRAIN_DIR}\\finetune.py\""
for a in "$@"; do
    # Escape any embedded double quotes for cmd: " -> "" (cmd's own escape)
    esc=$(printf "%s" "$a" | sed 's/"/""/g')
    PYTHON_LINE="${PYTHON_LINE} \"${esc}\""
done
PYTHON_LINE="${PYTHON_LINE} > \"${STDOUT_LOG}\" 2> \"${STDERR_LOG}\""

# Build the .bat content with CRLF line endings (Windows convention).
# Encode to base64 to avoid any quoting hell when piping through ssh -> PowerShell.
BAT_CONTENT=$(printf "@echo off\r\n%s\r\n" "$PYTHON_LINE")
BAT_B64=$(printf "%s" "$BAT_CONTENT" | base64 | tr -d '\n')

BAT_FILE="${OUTPUT_DIR_WIN}\\_run.bat"

LAUNCH_TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
LAUNCH_LABEL="paper-03 finetune detached @ ${LAUNCH_TS}"

echo "=========================================="
echo "🔬 Pod (BU3) — paper-03 detached training launch"
echo "🎩 Stefan audit: lid-close-safe ✅ (WMI Win32_Process.Create + cmd redirect)"
echo "Server: ${SERVER_USER}@${SERVER_HOST}:${SERVER_PORT}"
echo "Repo:   ${SERVER_REPO_WIN}"
echo "Output: ${OUTPUT_DIR_WIN}"
echo "Stdout: ${STDOUT_LOG}"
echo "Stderr: ${STDERR_LOG}"
echo "Pidfile:${PID_FILE}"
echo "=========================================="

# ---- Send PowerShell via stdin. Workflow:
#      1. mkdir output_dir
#      2. write _run.bat into it (single-line: python with cmd redirect)
#      3. Invoke-CimMethod Win32_Process.Create on `cmd /c <bat>` — this
#         spawns OUTSIDE the SSH job object so the run survives disconnect.
#      4. Returns ProcessId of cmd. cmd waits for python (via /c), so killing
#         cmd via taskkill /T cleanly kills the run tree.
ssh -p "$SERVER_PORT" -o ConnectTimeout=20 "${SERVER_USER}@${SERVER_HOST}" \
    "powershell -NoProfile -ExecutionPolicy Bypass -Command -" <<PS
\$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path '${OUTPUT_DIR_WIN}' | Out-Null
\$batContent = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('${BAT_B64}'))
Set-Content -Path '${BAT_FILE}' -Value \$batContent -Encoding ascii -NoNewline
\$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = 'cmd /c "${BAT_FILE}"'; CurrentDirectory = '${SERVER_TRAIN_DIR}' }
if (\$result.ReturnValue -ne 0) { Write-Host "WMI_FAIL ReturnValue=\$(\$result.ReturnValue)"; exit 3 }
\$cmdPid = \$result.ProcessId
\$cmdPid | Out-File -FilePath '${PID_FILE}' -Encoding ascii
\$meta = [pscustomobject]@{ pid = \$cmdPid; started = (Get-Date).ToString('o'); label = '${LAUNCH_LABEL}'; output = '${OUTPUT_DIR_WIN}'; stdout = '${STDOUT_LOG}'; stderr = '${STDERR_LOG}'; workdir = '${SERVER_TRAIN_DIR}'; bat_file = '${BAT_FILE}'; launcher = 'WMI Win32_Process.Create + cmd /c .bat' } | ConvertTo-Json
\$meta | Out-File -FilePath '${META_FILE}' -Encoding ascii
Write-Host "LAUNCHED PID=\$cmdPid"
Write-Host "STDOUT=${STDOUT_LOG}"
Write-Host "STDERR=${STDERR_LOG}"
Write-Host "PIDFILE=${PID_FILE}"
PS

echo ""
echo "✅ Process detached. Safe to close MacBook lid."
echo ""
echo "Companion commands (run from anywhere later):"
echo "    bash deploy/check_status.sh ${OUTPUT_DIR}"
echo "    bash deploy/tail_log.sh     ${OUTPUT_DIR}"
echo "    bash deploy/kill_run.sh     ${OUTPUT_DIR}"
