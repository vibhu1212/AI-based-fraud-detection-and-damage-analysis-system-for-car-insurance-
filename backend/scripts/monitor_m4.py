#!/usr/bin/env python3
"""Phase 8 — M4 training monitor.

Prints a live status block for the Phase 7 run and can write the same block to a
log, so a long run can be checked (or left unattended) without opening a notebook.

What it reports, all read from disk — it never touches weights:
  * trainer process alive?
  * epoch N/150, wall time so far, measured sec/epoch, projected finish
  * val fitness trend (last 5 epochs) and where the current ``best.pt`` sits
  * whether val mAP@50 has cleared the Phase 5 baseline floor (0.0074 box)
  * GPU VRAM + system RAM headroom (the D-07 constraint)
  * the pre-registered plan hash vs the run's recorded hash (tamper check)

Usage:
    backend/venv/bin/python backend/scripts/monitor_m4.py            # every 60 s
    backend/venv/bin/python backend/scripts/monitor_m4.py --once     # one shot
    backend/venv/bin/python backend/scripts/monitor_m4.py --interval 30 --log output/train_m4.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "backend" / "runs" / "damage_seg" / "m4_yolo11l_seg_v1"
PLAN = ROOT / "M4_TRAINING_PLAN.md"
PID_PATTERN = "train_m4_v1.py"
TARGET_EPOCHS = 150
BASELINE_VAL_BOX_MAP50 = 0.0074       # Phase 5, same split, same script
BASELINE_VAL_MASK_MAP50 = 0.0039


def proc_alive() -> bool:
    try:
        return subprocess.run(["pgrep", "-f", PID_PATTERN],
                              capture_output=True).returncode == 0
    except Exception:                                  # noqa: BLE001
        return False


def read_results() -> list[dict]:
    csv = RUN / "results.csv"
    if not csv.exists():
        return []
    rows: list[dict] = []
    lines = csv.read_text().splitlines()
    if not lines:
        return rows
    header = [h.strip() for h in lines[0].split(",")]
    for ln in lines[1:]:
        if not ln.strip():
            continue
        vals = [v.strip() for v in ln.split(",")]
        rows.append({header[i]: vals[i] for i in range(min(len(header), len(vals)))})
    return rows


def _f(row: dict, key: str) -> float | None:
    for k, v in row.items():
        if k.strip().lower() == key.lower():
            try:
                return float(v)
            except ValueError:
                return None
    return None


def plan_hash_ok() -> str:
    """Compare the plan file now vs the hash frozen into config.json at run start."""
    cfg = RUN / "config.json"
    if not cfg.exists():
        return "config.json not written yet"
    try:
        recorded = json.loads(cfg.read_text()).get("training_plan_sha256", "")
        current = hashlib.sha256(PLAN.read_bytes()).hexdigest()
        if not recorded:
            return "no plan hash recorded"
        return "MATCH (plan unchanged since epoch 1)" if recorded == current else \
            f"MISMATCH! plan edited after start: {recorded[:12]}… vs {current[:12]}…"
    except Exception as exc:                           # noqa: BLE001
        return f"unreadable ({exc})"


def gpu_ram() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        used, total = [int(x) for x in out.split(",")[:2]]
        return f"GPU {used}/{total} MiB ({100 * used // max(total, 1)}%)"
    except Exception:                                  # noqa: BLE001
        return "GPU n/a"


def sys_ram() -> str:
    try:
        info = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ":" not in ln:
                continue
            key, _, val = ln.partition(":")
            info[key.strip()] = val.strip()
        total = int(info["MemTotal"].split()[0])
        avail = int(info["MemAvailable"].split()[0])
        return f"RAM avail {avail // 1024}/{total // 1024} MiB"
    except Exception:                                  # noqa: BLE001
        return "RAM n/a"


def snapshot() -> str:
    alive = proc_alive()
    rows = read_results()
    n = len(rows)
    out = ["─" * 66,
           f"  status : {'RUNNING' if alive else 'STOPPED'}   "
           f"epoch {n}/{TARGET_EPOCHS}",
           f"  plan   : {plan_hash_ok()}",
           f"  system : {gpu_ram()} | {sys_ram()}"]

    if not rows:
        out.append("  results.csv not written yet (no completed epoch)")
        out.append("─" * 66)
        return "\n".join(out)

    last = rows[-1]
    box50 = _f(last, "metrics/mAP50(B)")
    mask50 = _f(last, "metrics/mAP50(M)")
    mask95 = _f(last, "metrics/mAP50-95(M)")
    fitness = _f(last, "fitness")
    out.append(f"  latest : box mAP@50 {box50 if box50 is None else round(box50, 4)}"
               f" | mask mAP@50 {mask50 if mask50 is None else round(mask50, 4)}"
               f" | mask mAP@50-95 {mask95 if mask95 is None else round(mask95, 4)}")
    if fitness is not None:
        out.append(f"           fitness {round(fitness, 4)}  "
                   f"(best.pt tracks this; selection rule §3.2)")

    cleared = (box50 or 0) > BASELINE_VAL_BOX_MAP50
    out.append(f"  baseline gate: val box mAP@50 > {BASELINE_VAL_BOX_MAP50} "
               f"-> {'YES' if cleared else 'not yet'}   "
               f"(mask floor {BASELINE_VAL_MASK_MAP50})")

    trend = rows[-5:]
    vals = [(_f(r, "metrics/mAP50(M)") or 0) for r in trend]
    out.append("  last 5 mask mAP@50: " +
               " ".join(f"{v:.4f}" for v in vals))

    # timing
    try:
        epochs = [int(float(_f(r, "epoch") or 0)) for r in rows]
        times = [float(r.get("time") or 0) for r in rows if (r.get("time") or "").strip()]
        if times and len(times) >= 2:
            span = times[-1] - times[0]
            done = len(times) - 1
            sec_ep = span / max(done, 1)
            remain = (TARGET_EPOCHS - n) * sec_ep
            out.append(f"  speed  : {sec_ep:.0f} s/epoch (measured) | "
                       f"ETA {remain / 3600:.1f} h for {max(TARGET_EPOCHS - n, 0)} epochs")
    except Exception:                                  # noqa: BLE001
        pass

    best = RUN / "weights" / "best.pt"
    last_pt = RUN / "weights" / "last.pt"
    out.append(f"  weights: best.pt {'OK' if best.exists() else 'missing'} | "
               f"last.pt {'OK' if last_pt.exists() else 'missing'}")
    out.append("─" * 66)
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="print one snapshot and exit")
    ap.add_argument("--interval", type=int, default=60, help="seconds between snapshots")
    ap.add_argument("--name", default=None,
                    help="run dir name to monitor (default: m4_yolo11l_seg_v1)")
    ap.add_argument("--log", type=Path, default=None,
                    help="append every snapshot to this file")
    ap.add_argument("--stop-when-done", action="store_true",
                    help="exit 0 once epochs complete AND the trainer has exited")
    args = ap.parse_args()

    if args.name:
        global RUN
        RUN = RUN.parent / args.name

    if not RUN.is_dir() and args.once:
        print(f"[info] run dir does not exist yet: {RUN}")
        return 0

    print(f"monitoring {RUN} (Ctrl+C to stop)")
    while True:
        text = snapshot()
        print(text, flush=True)
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with args.log.open("a") as fh:
                fh.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n{text}\n")
        if args.once:
            return 0
        rows = read_results()
        if args.stop_when_done and len(rows) >= TARGET_EPOCHS and not proc_alive():
            print("[monitor] training finished (epochs complete, process gone)")
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[monitor] stopped")
        raise SystemExit(0)
