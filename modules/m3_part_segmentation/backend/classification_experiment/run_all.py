#!/usr/bin/env python3
"""
run_all.py – Master orchestrator for the 4-step classification experiment.
Usage:
    python run_all.py [--steps 1 2 3 4]  (default: all)
"""
import argparse, subprocess, sys, time
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent

STEPS = {
    1: ("step1_prepare_datasets.py",  "Dataset Preparation"),
    2: ("step2_train_models.py",      "Model Training"),
    3: ("step3_evaluate_models.py",   "Model Evaluation"),
    4: ("step4_generate_excel.py",    "Excel Report Generation"),
}

def run_step(step_num: int):
    script, desc = STEPS[step_num]
    print(f"\n{'='*70}")
    print(f"  STEP {step_num}: {desc}")
    print(f"{'='*70}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / script)],
        cwd=str(SCRIPT_DIR),
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n❌  Step {step_num} FAILED (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n✓  Step {step_num} completed in {elapsed/60:.1f} min")
    return elapsed

def main():
    parser = argparse.ArgumentParser(description="Run classification experiment pipeline")
    parser.add_argument("--steps", nargs="+", type=int, default=[1,2,3,4],
                        help="Steps to run (1=prepare, 2=train, 3=evaluate, 4=excel)")
    args = parser.parse_args()

    total_start = time.time()
    print(f"\n{'#'*70}")
    print(f"  M3 Classification Experiment Pipeline")
    print(f"  Running steps: {args.steps}")
    print(f"{'#'*70}")

    for s in sorted(args.steps):
        if s not in STEPS:
            print(f"  Unknown step: {s}, skipping")
            continue
        run_step(s)

    total = time.time() - total_start
    print(f"\n{'#'*70}")
    print(f"  ALL DONE — Total time: {total/60:.1f} min")
    print(f"{'#'*70}")

if __name__ == "__main__":
    main()
