#!/bin/bash
# Quick training monitor — run from any terminal
LOG="/home/kartikay/Desktop/car detection/backend/classification_experiment/training_logs/run_all.log"

echo "=== Classification Experiment – Live Monitor ==="
echo "Log: $LOG"
echo ""

if [ ! -f "$LOG" ]; then
  echo "Log file not found. Is training running?"
  exit 1
fi

echo "--- Progress (epoch lines) ---"
grep -E "Epoch|Training Model|Step [0-9]|ALL DONE|FAILED|checkpoint" "$LOG" 2>/dev/null | tail -30

echo ""
echo "--- Last 5 lines ---"
tail -5 "$LOG"

echo ""
echo "--- Process status ---"
ps aux | grep "run_all.py" | grep -v grep | awk '{print "PID:", $2, "CPU:", $3"%", "MEM:", $4"%"}' || echo "Process not running (may have completed)"
