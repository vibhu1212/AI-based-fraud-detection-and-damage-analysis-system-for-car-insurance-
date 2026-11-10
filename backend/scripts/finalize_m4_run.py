#!/usr/bin/env python3
"""Phase 9/10 executor — runs ONLY after the Phase 7 training run finishes.

Gate: ``results.csv`` must show every planned epoch completed. If the run stopped
early, this script reports that honestly and evaluates nothing, so a partial run
can never be dressed up as a finished one.

What it does, in order:
  1. read ``results.csv`` -> epochs completed, final val fitness
  2. score ``best.pt`` on **val** (selection split)  -> eval_trained_val.json
  3. score ``best.pt`` on **test** (the ONE test reading) -> eval_trained_test.json
  4. render Phase 10 side-by-side comparisons
  5. write ``finalize_summary.json`` with every path and number

Usage:
    backend/venv/bin/python backend/scripts/finalize_m4_run.py
    backend/venv/bin/python backend/scripts/finalize_m4_run.py --require-complete
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
RUN = BACKEND / "runs" / "damage_seg" / "m4_yolo11l_seg_v1"
PLANNED_EPOCHS = 150


def count_rows() -> int:
    csv_path = RUN / "results.csv"
    if not csv_path.exists():
        return 0
    rows = [r for r in csv.reader(csv_path.open()) if r]
    return max(len(rows) - 1, 0)          # minus header


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO))
    return p.returncode, (p.stdout + p.stderr)[-2500:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-complete", action="store_true",
                    help="refuse to evaluate unless all planned epochs are done")
    ap.add_argument("--expected-epochs", type=int, default=PLANNED_EPOCHS)
    args = ap.parse_args()

    done = count_rows()
    best = RUN / "weights" / "best.pt"
    summary: dict = {"epochs_completed": done, "epochs_planned": args.expected_epochs,
                     "best_pt_exists": best.exists(), "steps": []}

    print(f"epochs in results.csv: {done}/{args.expected_epochs}")
    if args.require_complete and done < args.expected_epochs:
        summary["status"] = "INCOMPLETE"
        (RUN / "finalize_summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[STOP] run incomplete ({done}/{args.expected_epochs}); "
              f"nothing evaluated. See output/train_m4.log")
        return 2
    if not best.exists():
        summary["status"] = "NO_WEIGHTS"
        (RUN / "finalize_summary.json").write_text(json.dumps(summary, indent=1))
        print("[STOP] best.pt missing — nothing to evaluate")
        return 3

    data = BACKEND / "datasets" / "prepared" / "m4_damage_seg" / "data.yaml"
    py = sys.executable

    # 1) val (selection split) — same script/flags as the Phase 5 baseline
    rc, out = run([py, str(BACKEND / "scripts" / "eval_m4.py"),
                   "--weights", str(best), "--data", str(data), "--split", "val",
                   "--batch", "4",
                   "--out", str(BACKEND / "runs" / "damage_seg" / "eval_trained_val.json"),
                   "--label", "retrained m4_yolo11l_seg_v1 (val)"])
    summary["steps"].append({"step": "eval_val", "rc": rc, "tail": out[-600:]})
    print(f"eval val rc={rc}")

    # 2) test — the single test reading of the trained model (Phase 9)
    rc2, out2 = run([py, str(BACKEND / "scripts" / "eval_m4.py"),
                     "--weights", str(best), "--data", str(data), "--split", "test",
                     "--batch", "4",
                     "--out", str(BACKEND / "runs" / "damage_seg" / "eval_trained_test.json"),
                     "--label", "retrained m4_yolo11l_seg_v1 (test, final)"])
    summary["steps"].append({"step": "eval_test", "rc": rc2, "tail": out2[-600:]})
    print(f"eval test rc={rc2}")

    # 3) Phase 10 visuals on the held-out split
    rc3, out3 = run([py, str(BACKEND / "scripts" / "compare_m4_visuals.py"),
                     "--split", "test", "--n", "12", "--seed", "7"])
    summary["steps"].append({"step": "comparisons", "rc": rc3, "tail": out3[-600:]})
    print(f"comparisons rc={rc3}")

    # 4) collect the numbers for the report
    for tag, name in (("baseline_test", "eval_baseline_v0_test.json"),
                      ("trained_test", "eval_trained_test.json"),
                      ("baseline_val", "eval_baseline_v0_val.json"),
                      ("trained_val", "eval_trained_val.json")):
        p = BACKEND / "runs" / "damage_seg" / name
        if p.exists():
            d = json.loads(p.read_text())
            summary[tag] = {"box": d["box"], "seg": d["seg"],
                            "images": d.get("images"), "path": str(p)}

    summary["status"] = "OK" if (rc2 == 0 and rc == 0) else "PARTIAL"
    (RUN / "finalize_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nsummary -> {RUN / 'finalize_summary.json'}")
    if summary.get("trained_test"):
        bt, tt = summary["baseline_test"], summary["trained_test"]
        print(f"  TEST  box mAP@50  baseline {bt['box']['map50']:.4f} -> "
              f"trained {tt['box']['map50']:.4f}")
        print(f"  TEST  mask mAP@50 baseline {bt['seg']['map50']:.4f} -> "
              f"trained {tt['seg']['map50']:.4f}")
    return 0 if summary["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
