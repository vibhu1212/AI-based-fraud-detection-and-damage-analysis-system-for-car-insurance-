#!/usr/bin/env python3
"""Phase 8 — training stall watchdog.

The autoresume driver restarts the trainer when it *dies*, but a trainer that
merely **hangs** (dataloader deadlock, GPU lockup, swap thrash) never dies, and
the completion watcher would wait forever while the user is away. This watchdog
notices "no new epoch for STALL_MINUTES while the process is alive" and restarts
the driver — the same recovery autoresume performs after a crash, so the cost is
at worst one epoch (never the run: ``last.pt`` is written every epoch).

Deliberately conservative:
  * it only acts after STALL_MINUTES of zero progress, far longer than any real
    epoch (~111 s measured) or validation pass (~2 min);
  * it records every action in ``output/m4_watchdog.log`` so nothing happens
    silently;
  * it never touches weights — only the processes;
  * it gives up after MAX_RESTARTS so a genuinely broken state cannot loop.

Usage:  nohup backend/venv/bin/python backend/scripts/watchdog_m4.py \
            > output/m4_watchdog.log 2>&1 &
"""
from __future__ import annotations

import subprocess
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "backend" / "runs" / "damage_seg" / "m4_yolo11l_seg_v1"
RESULTS = RUN / "results.csv"
TRAIN_LOG = REPO / "output" / "train_m4.log"
DRIVER = "train_m4_v3_autoresume.py"
CHILD = "train_m4_v1.py"

STALL_S = 30 * 60          # no new epoch for 30 min = 16x the measured epoch time
POLL_S = 60
MAX_RESTARTS = 10

# Overridden in main() from --name/--log/--epochs/--forward so one watchdog can
# guard ANY M4 run (E0 or E3) instead of hardcoding the E0 run dir.
DRIVER_ARGS: list[str] = []      # forwarded to the autoresume driver on restart
TARGET_EPOCHS = 150


def apply_args(name: str, log_path: str, epochs: int, forward: list[str]) -> None:
    global RUN, RESULTS, TRAIN_LOG, DRIVER_ARGS, TARGET_EPOCHS
    if name:
        RUN = RUN.parent / name
        RESULTS = RUN / "results.csv"
    if log_path:
        TRAIN_LOG = Path(log_path)
    TARGET_EPOCHS = epochs
    DRIVER_ARGS = [a for a in forward if a != "--fresh"]


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def rows() -> int:
    if not RESULTS.exists():
        return 0
    try:
        lines = [l for l in RESULTS.read_text().splitlines() if l.strip()]
        return max(len(lines) - 1, 0)
    except OSError:
        return 0


def alive(pattern: str) -> bool:
    try:
        return subprocess.run(["pgrep", "-f", pattern],
                              capture_output=True).returncode == 0
    except Exception:                                  # noqa: BLE001
        return False


def tail_log(n: int = 6) -> str:
    try:
        txt = TRAIN_LOG.read_text(errors="ignore").replace("\r", "\n")
        return " | ".join(l.strip() for l in txt.splitlines() if l.strip())[-600:]
    except OSError:
        return "(no log)"


def kill_driver_and_child() -> None:
    for pat in (DRIVER, CHILD):
        subprocess.run(["pkill", "-f", pat], capture_output=True)
    time.sleep(10)


def main() -> int:
    log(f"watchdog up; target run {RUN.name}; stall threshold {STALL_S // 60} min")
    last_rows, last_change, restarts, done_logged = rows(), time.time(), 0, False

    while True:
        time.sleep(POLL_S)
        r = rows()
        driver_alive = alive(DRIVER)
        child_alive = alive(CHILD)

        if r > last_rows:
            last_rows, last_change = r, time.time()

        # finished?
        if r >= TARGET_EPOCHS and not child_alive and not done_logged:
            log(f"COMPLETE: {r}/{TARGET_EPOCHS} epochs, trainer exited. "
                f"Watchdog standing down.")
            done_logged = True
            return 0
        if not driver_alive and not child_alive and r > 0 and not done_logged:
            log(f"trainer exited at {r}/{TARGET_EPOCHS} epochs (autoresume ended) — "
                f"watchdog standing down; finalize step will report honestly.")
            done_logged = True
            return 0

        idle_for = time.time() - last_change
        if driver_alive and idle_for > STALL_S:
            restarts += 1
            if restarts > MAX_RESTARTS:
                log(f"GIVING UP after {MAX_RESTARTS} restarts at {r}/{TARGET_EPOCHS}. "
                    f"last log: {tail_log()}")
                return 1
            log(f"STALL: no new epoch for {idle_for // 60} min at {r}/{TARGET_EPOCHS} — "
                f"restarting driver (restart {restarts}/{MAX_RESTARTS})")
            log(f"      last log: {tail_log()}")
            kill_driver_and_child()
            with TRAIN_LOG.open("a") as fh:
                fh.write(f"\n[watchdog] stall restart at {r} epochs "
                         f"{datetime.now():%Y-%m-%d %H:%M:%S}\n")
            # forward --name/--data so the restart resumes the SAME run
            subprocess.Popen(
                ["nohup", str(REPO / "backend" / "venv" / "bin" / "python"),
                 str(REPO / "backend" / "scripts" / DRIVER)] + DRIVER_ARGS,
                cwd=str(REPO), stdout=TRAIN_LOG.open("a"),
                stderr=subprocess.STDOUT, start_new_session=True)
            last_change = time.time()
            last_rows = rows()
            log("      driver relaunched; resume is automatic from last.pt")

        if int(idle_for) % 600 < POLL_S:
            log(f"heartbeat: {r}/{TARGET_EPOCHS} epochs, "
                f"driver={'up' if driver_alive else 'down'}"
                f", child={'up' if child_alive else 'down'}, "
                f"RAM avail {int(int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]) / 1024)} MiB")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="m4_yolo11l_seg_v1",
                    help="run dir name to guard (default: E0)")
    ap.add_argument("--data", default=None,
                    help="dataset dir forwarded to the driver on restart "
                         "(E3 uses m4_damage_seg_e3)")
    ap.add_argument("--log", default=None,
                    help="training log to tail/append (default: output/train_m4.log)")
    ap.add_argument("--epochs", type=int, default=150)
    a = ap.parse_args()
    # driver restart args: always name; data when given. --fresh never forwarded.
    fwd = ["--name", a.name] + (["--data", a.data] if a.data else [])
    apply_args(a.name, a.log, a.epochs, fwd)
    raise SystemExit(main())
