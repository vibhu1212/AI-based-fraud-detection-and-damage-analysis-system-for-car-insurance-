#!/usr/bin/env python3
"""Crash-proof driver for ``train_m4_v1.py`` (Phase 7/8).

Why this exists
---------------
The M3 run of this project once vanished mid-training with no OOM record and no
script error — only ``last.pt`` written at every epoch boundary saved the night.
This wrapper makes sure the trainer *gets restarted*, so a death at 03:00 costs at
most **one epoch**, never the run.

Safety rules
------------
* every restart is a plain resume — ``--fresh`` is forwarded on the FIRST launch
  only, because forwarding it later would mean "throw away last.pt", the exact
  checkpoint the restart exists to protect;
* stops the moment ``last.pt`` reports all target epochs complete;
* stops if the trainer exits 0 with no progress (it decided it is finished),
  so it can never spin forever;
* gives up after ``MAX_RESTARTS`` consecutive failures instead of thrashing;
* never touches weights itself — it only re-invokes the driver.

Usage
-----
    backend/venv/bin/python backend/scripts/train_m4_v3_autoresume.py
    backend/venv/bin/python backend/scripts/train_m4_v3_autoresume.py --fresh --epochs 150
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "backend" / "scripts" / "train_m4_v1.py"
RUN = ROOT / "backend" / "runs" / "damage_seg" / "m4_yolo11l_seg_v1"
WEIGHTS = RUN / "weights"

RESTART_DELAY_S = 15
MAX_RESTARTS = 60


def state(weights_dir: Path = WEIGHTS) -> tuple[int, int]:
    """``(epochs_completed, target_epochs)`` from last.pt, or ``(-1, -1)``."""
    try:
        import torch
        ck = torch.load(weights_dir / "last.pt", map_location="cpu", weights_only=False)
        completed = int(ck.get("epoch", -1)) + 1
        target = int((ck.get("train_args") or {}).get("epochs", 150))
        return completed, target
    except Exception:                              # noqa: BLE001
        return -1, -1


def main() -> int:
    print(f"[autoresume] driving {SCRIPT.name}", flush=True)

    # The run dir is wherever --name points (default: the E0 run), so state()
    # checks the run this wrapper was actually started for.
    argv = sys.argv[1:]
    name = RUN.name
    for i, a in enumerate(argv):
        if a == "--name" and i + 1 < len(argv):
            name = argv[i + 1]
        elif a.startswith("--name="):
            name = a.split("=", 1)[1]
    run = RUN.parent / name
    print(f"[autoresume] run dir  {run}", flush=True)

    extra_args = argv
    first_launch = True
    if extra_args:
        print(f"[autoresume] first launch only: {' '.join(extra_args)}", flush=True)

    restarts = 0
    while True:
        completed, target = state(run / "weights")

        if completed >= 0 and completed >= target:
            print(f"[autoresume] COMPLETE — {completed}/{target} epochs", flush=True)
            return 0
        if completed >= 0:
            print(f"[autoresume] next epoch {completed + 1}/{target} "
                  f"(restarts so far: {restarts})", flush=True)

        t0 = time.time()
        cmd = [sys.executable, str(SCRIPT)]
        if first_launch:
            cmd += extra_args
        else:
            # Restart: forward everything EXCEPT --fresh. Dropping --name/--data
            # here would silently resume the WRONG run (E0) after a crash.
            cmd += [a for a in extra_args if a != "--fresh"]
        first_launch = False
        rc = subprocess.call(cmd)
        elapsed = time.time() - t0
        after, target_after = state(run / "weights")

        if after >= 0 and after >= target_after:
            print(f"[autoresume] COMPLETE after {after}/{target_after} epochs", flush=True)
            return 0

        gained = after - completed if (after >= 0 and completed >= 0) else -1

        if rc == 0 and gained <= 0 and completed >= 0:
            print("[autoresume] trainer exited cleanly with no further progress; "
                  "stopping.", flush=True)
            return 0

        restarts += 1
        if restarts > MAX_RESTARTS:
            print(f"[autoresume] giving up after {MAX_RESTARTS} restarts (rc={rc})",
                  flush=True)
            return 1

        print(f"[autoresume] trainer died rc={rc} after {elapsed:.0f}s; "
              f"{max(after, 0)} epochs safe; restart #{restarts} in {RESTART_DELAY_S}s",
              flush=True)
        time.sleep(RESTART_DELAY_S)


if __name__ == "__main__":
    raise SystemExit(main())
