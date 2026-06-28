"""
Monitor M3 v2 training and update Excel when complete.
Run separately: python3 backend/scripts/monitor_m3_v2.py
"""

import time, subprocess, sys
from pathlib import Path

RUNS  = Path("backend/runs/part_segmentation")
LOG   = Path("output/train_m3_v2.log")
PID_CHECK = "train_m3_v2.py"

MODEL_DIRS = [
    ("yolo11l_parts_surveyor_v2",     "Part Seg — Surveyor"),
    ("yolo11l_parts_google_video_v2", "Part Seg — Google/Video"),
    ("yolo11l_parts_combined_v2",     "Part Seg — Combined"),
]

def is_training_running():
    r = subprocess.run(["pgrep", "-f", PID_CHECK], capture_output=True)
    return r.returncode == 0

def get_current_epoch(run_name):
    csv = RUNS / run_name / "results.csv"
    if not csv.exists():
        return 0
    try:
        import pandas as pd
        df = pd.read_csv(csv)
        return len(df)
    except:
        return 0

def print_progress():
    print("\n" + "─"*60)
    print(f"  Status: {'🟢 RUNNING' if is_training_running() else '🔴 STOPPED'}")
    for run_name, label in MODEL_DIRS:
        epoch = get_current_epoch(run_name)
        best  = (RUNS / run_name / "weights" / "best.pt").exists()
        print(f"  {label:<30} epoch={epoch:>3}/80  best={'✓' if best else '…'}")
    print("─"*60)

if __name__ == "__main__":
    print("Monitoring M3 v2 training (Ctrl+C to stop monitor)...")
    while True:
        print_progress()
        if not is_training_running():
            # Check if all three completed
            all_done = all(
                (RUNS / r / "weights" / "best.pt").exists()
                for r, _ in MODEL_DIRS
            )
            if all_done:
                print("\n✅ All three models trained! Updating Excel sheet...")
                subprocess.run(["python3", "backend/scripts/update_excel_m3_v2.py"])
            else:
                print("\n⚠️  Training stopped but not all models have best.pt")
            break
        time.sleep(60)
