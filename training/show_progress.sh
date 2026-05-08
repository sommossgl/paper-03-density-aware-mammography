#!/usr/bin/env bash
# show_progress.sh - quick snapshot of all training runs in paper-03
# Usage:
#   bash training/show_progress.sh
#   bash training/show_progress.sh --watch    # auto-refresh every 5s

WATCH=""
if [ "${1:-}" = "--watch" ]; then
    WATCH="watch -n 5 -t"
fi

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUNS_DIR="$REPO_DIR/training/runs"

show_once() {
    echo "===== paper-03 training progress @ $(date +%H:%M:%S) ====="
    echo ""

    # Active python processes
    local procs
    procs=$(ps aux | grep -E 'python.*finetune.py|python.*linear_probe' | grep -v grep | awk '{for(i=11;i<=NF;i++)printf "%s ", $i; print ""}' | head -3)
    if [ -n "$procs" ]; then
        echo "ACTIVE TRAINING PROCESSES:"
        echo "$procs" | head -3
    else
        echo "No active training process."
    fi
    echo ""

    # Each run dir status
    if [ -d "$RUNS_DIR" ]; then
        echo "RUNS STATUS:"
        printf "  %-40s %-12s %-10s %s\n" "RUN" "STATUS" "VAL_AUC" "LATEST"
        for d in "$RUNS_DIR"/*/; do
            [ -d "$d" ] || continue
            local name status val_auc latest
            name=$(basename "$d")
            if [ -f "$d/metrics.json" ]; then
                status="DONE"
                val_auc=$(python3 -c "import json; m=json.load(open('$d/metrics.json')); print(f\"{m.get('best_auc', m.get('val_auc', 'NA')):.4f}\" if isinstance(m.get('best_auc', m.get('val_auc')), float) else 'NA')" 2>/dev/null || echo "NA")
            elif [ -f "$d/best.pt" ]; then
                status="RUNNING"
                val_auc="-"
            else
                status="STARTED"
                val_auc="-"
            fi
            latest=$(ls -t "$d" 2>/dev/null | head -1)
            printf "  %-40s %-12s %-10s %s\n" "$name" "$status" "$val_auc" "$latest"
        done
    fi
    echo ""

    # Tail last N lines from any active log
    local log
    for d in "$RUNS_DIR"/*/; do
        log="$d/train.log"
        if [ -f "$log" ]; then
            local mtime now age_s
            mtime=$(stat -f "%m" "$log" 2>/dev/null || stat -c "%Y" "$log" 2>/dev/null)
            now=$(date +%s)
            age_s=$((now - mtime))
            if [ "$age_s" -lt 60 ]; then
                echo "LATEST FROM $(basename "$d") (last 5 lines):"
                tail -5 "$log"
                echo ""
            fi
        fi
    done
}

if [ -n "$WATCH" ]; then
    $WATCH "bash $0"
else
    show_once
fi
