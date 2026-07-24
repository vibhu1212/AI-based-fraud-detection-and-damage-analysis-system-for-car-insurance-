#!/bin/bash

# Exit on error
set -e

# Define directories
BASE_DIR="/home/kartikay/Desktop/car detection"
PYTHON_BIN="$BASE_DIR/backend/venv/bin/python3"
LOG_DIR="$BASE_DIR/backend/classification_experiment/training_logs"
PIPELINE_LOG="$LOG_DIR/pipeline.log"
RETRAIN_LOG="$LOG_DIR/retrain_all.log"

mkdir -p "$LOG_DIR"

# Check if background flag is passed
if [ "$1" == "--background" ]; then
    echo "======================================================================"
    echo " Starting Retraining & Evaluation Pipeline in Background"
    echo "======================================================================"
    # Run ourselves in background without the flag, redirecting to pipeline.log
    nohup "$0" --run-internal > "$PIPELINE_LOG" 2>&1 &
    BG_PID=$!
    echo "Pipeline started in background with PID: $BG_PID"
    echo "To live track the pipeline execution, run:"
    echo "  tail -f \"$PIPELINE_LOG\""
    echo "To live track the detailed training logs, run:"
    echo "  tail -f \"$RETRAIN_LOG\""
    echo "======================================================================"
    exit 0
fi

# Internal run block
echo "======================================================================"
echo " Starting M3 Vehicle Part Classification Retraining & Evaluation Pipeline"
echo "======================================================================"
echo "Timestamp: $(date)"

# Check if CUDA is available
echo "Checking CUDA availability..."
"$PYTHON_BIN" -c "import torch; print('  PyTorch Version:', torch.__version__); print('  CUDA Available:', torch.cuda.is_available()); print('  Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo ""
echo "Step 1/2: Retraining Surveyor, Google, and Combined classification models..."
echo "  Logging training details to: $RETRAIN_LOG"
echo "  Training will take ~30-45 minutes depending on early stopping..."
"$PYTHON_BIN" "$BASE_DIR/backend/classification_experiment/retrain_all_models.py"

echo ""
echo "Step 2/2: Running evaluation on all splits & updating Excel Weekly Schedule..."
"$PYTHON_BIN" "$BASE_DIR/backend/classification_experiment/evaluate_and_update.py"

echo ""
echo "======================================================================"
echo " ✅ Pipeline completed successfully!"
echo "======================================================================"
