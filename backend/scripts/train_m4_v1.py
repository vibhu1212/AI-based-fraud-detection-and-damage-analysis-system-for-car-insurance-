#!/usr/bin/env python3
"""M4 damage-segmentation training driver (Phase 7 of the 12-phase programme).

Configuration is declared in ``M4_TRAINING_PLAN.md`` §3 — that file is hashed into
the run's ``config.json`` so the pre-registered settings can be shown to have been
written *before* epoch 1.

Safety rules (M4_TRAINING_PLAN.md §4):
  * resume from ``last.pt`` is the DEFAULT — optimizer, LR schedule and epoch
    counter come back from the checkpoint, so a crash costs at most one epoch;
  * ``best.pt`` is only ever rewritten by Ultralytics on a fitness improvement,
    and this script never deletes weights;
  * the frozen baseline run (``yolo11l_damage_seg_local``) can NOT be used as the
    project name — it is protected by an explicit refusal below;
  * only ``val`` is evaluated here; ``test`` is read exactly twice in the whole
    programme (Phase 5 done, Phase 9 final) so no tuning can leak from it.

Usage:
    backend/venv/bin/python backend/scripts/train_m4_v1.py                 # resume/fresh
    backend/venv/bin/python backend/scripts/train_m4_v1.py --fresh --epochs 150
    backend/venv/bin/python backend/scripts/train_m4_v3_autoresume.py      # crash-proof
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
BACKEND = ROOT / "backend"
RUNS = BACKEND / "runs" / "damage_seg"
DATA = BACKEND / "datasets" / "prepared" / "m4_damage_seg"
PRETRAINED = ROOT / "yolo11l-seg.pt"
PLAN = ROOT / "M4_TRAINING_PLAN.md"
BASELINE_RUN = "yolo11l_damage_seg_local"       # protected: never written to
RUN_NAME = "m4_yolo11l_seg_v1"

# Frozen by M4_TRAINING_PLAN.md §3.1 (D-07 conservative profile).
COMMON = dict(
    task="segment",
    imgsz=640,
    batch=2,            # D-07: 6 GiB GPU, ~3.5 GiB RAM available
    workers=2,          # D-07: RAM pressure
    cache=False,        # D-07: no RAM to cache images
    device=0,
    amp=True,
    epochs=150,
    patience=30,
    optimizer="auto",
    seed=42,
    save_period=-1,
    plots=True,
    val=True,
    exist_ok=True,
    verbose=True,
    overlap_mask=True,
    mask_ratio=4,
    close_mosaic=10,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _pip_freeze() -> str:
    try:
        return subprocess.run([sys.executable, "-m", "pip", "freeze"],
                              capture_output=True, text=True, timeout=180).stdout
    except Exception as exc:                       # noqa: BLE001
        return f"pip freeze failed: {exc}\n"


def snapshot_run_config(outdir: Path, args: argparse.Namespace, keep: bool = False) -> None:
    """Persist config + env next to the weights. ``keep=True`` (resume path)
    preserves the ORIGINAL config.json so restarts never replace the real
    training settings with ``{"resume": true}``."""
    outdir.mkdir(parents=True, exist_ok=True)
    if keep and (outdir / "config.json").exists():
        (outdir / "environment.txt").write_text(_pip_freeze())
        return
    (outdir / "config.json").write_text(json.dumps({
        "run_name": RUN_NAME if args.name == RUN_NAME else args.name,
        "dataset": str(Path(args.data).resolve()),
        "dataset_manifest": str(Path(args.data).resolve() / "manifest.json"),
        "training_plan": str(PLAN),
        "training_plan_sha256": _sha256(PLAN),     # proves §3 pre-registration
        "pretrained": str(PRETRAINED),
        # cycle-2: explicit --init (Strategy C fine-tunes from E3 best.pt)
        "init_weights": str(Path(args.init).resolve()) if args.init else str(PRETRAINED),
        # EFFECTIVE settings (CLI overrides applied) — recording the defaults
        # instead would make config.json claim epochs=150 for a 1-epoch run.
        "hyperparameters": {**COMMON, "epochs": args.epochs, "batch": args.batch,
                            "workers": args.workers},
        "declared_defaults": COMMON,
        "cli_args": vars(args),
        "train_script": str(Path(__file__)),
        "python": sys.version,
        "note": "test split is NOT evaluated by this script (Phase 9 only)",
    }, indent=1, default=str))
    (outdir / "environment.txt").write_text(_pip_freeze())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=COMMON["epochs"])
    ap.add_argument("--batch", type=int, default=COMMON["batch"])
    ap.add_argument("--workers", type=int, default=COMMON["workers"])
    ap.add_argument("--data", default=str(DATA),
                    help="dataset dir containing data.yaml + manifest.json "
                         "(default: the frozen E0 dataset)")
    ap.add_argument("--name", default=RUN_NAME,
                    help="run name; must not be the protected baseline run")
    ap.add_argument("--resume", action="store_true",
                    help="explicit no-op: resuming from last.pt is the default")
    ap.add_argument("--fresh", action="store_true",
                    help="DISCARD last.pt and restart from yolo11l-seg.pt")
    ap.add_argument("--init", default=None,
                    help="init checkpoint for a FRESH run (cycle-2 Strategy C "
                         "fine-tunes from E3 best.pt; default: yolo11l-seg.pt — "
                         "identical to cycle-1 behaviour)")
    ap.add_argument("--force", action="store_true",
                    help="retrain a run that already produced best.pt")
    args = ap.parse_args()
    data_dir = Path(args.data).resolve()

    # ---- guards ----------------------------------------------------------- #
    if BASELINE_RUN in args.name:
        sys.exit(f"[ERROR] '{args.name}' contains the protected baseline run name "
                 f"'{BASELINE_RUN}'. The Phase 5 baseline weights must never be "
                 f"written to — pick another --name.")
    if not PRETRAINED.exists():
        sys.exit(f"[ERROR] pretrained weights not found: {PRETRAINED}")
    if not (data_dir / "data.yaml").exists():
        sys.exit(f"[ERROR] dataset not found: {data_dir} — run prepare script")
    if not (data_dir / "manifest.json").exists():
        sys.exit(f"[ERROR] manifest missing: {data_dir / 'manifest.json'}")
    init_path = Path(args.init).resolve() if args.init else PRETRAINED
    if not init_path.exists():
        sys.exit(f"[ERROR] init weights not found: {init_path}")

    manifest = json.loads((data_dir / "manifest.json").read_text())
    coverage = manifest["split"]["class_coverage_complete"]
    if not all(coverage.values()):
        sys.exit(f"[ERROR] class coverage incomplete in {coverage} — re-run "
                 f"prepare_m4_dataset.py")
    neg = manifest["counts"]["negative_images_total"]
    if neg != 123:
        print(f"[WARN] negative image count {neg} != audited 123 — check the source")

    outdir = RUNS / args.name
    best = outdir / "weights" / "best.pt"
    last = outdir / "weights" / "last.pt"

    # resume decision: last.pt wins (the old "best.pt exists -> skip" bug left
    # interrupted runs reporting success; see train_m3_v3.py commentary)
    can_resume = last.exists() and not args.fresh
    if can_resume:
        pass
    elif best.exists() and not args.force:
        print(f"[skip] {best} exists and there is no last.pt to resume from.")
        print("       Pass --force to retrain from the pretrained weights.")
        return 0

    snapshot_run_config(outdir, args, keep=can_resume)

    from ultralytics import YOLO

    train_args = {k: v for k, v in COMMON.items() if k != "task"}
    train_args.update(epochs=args.epochs, batch=args.batch, workers=args.workers,
                      cache=COMMON["cache"])

    if can_resume:
        print(f"[resume] {last}")
        model = YOLO(str(last))
        stored = int(getattr(model, "ckpt", {}).get("epoch", -1))
        print(f"         checkpoint from end of epoch {stored + 1}; Ultralytics "
              f"restores optimizer + LR schedule + epoch counter.")
        t0 = time.time()
        model.train(resume=True)
    else:
        nc = len(manifest["class_mapping"]["m4_order"])
        print(f"[train] {init_path} -> {outdir}")
        print(f"        {manifest['counts']['source_images']} source images, nc={nc}, "
              f"epochs={args.epochs}, batch={args.batch}, workers={args.workers}, "
              f"seed={COMMON['seed']}  (plan sha256 "
              f"{_sha256(PLAN)[:16]}…)")
        model = YOLO(str(init_path))
        t0 = time.time()
        model.train(data=str(data_dir / "data.yaml"), project=str(RUNS),
                    name=args.name, **train_args)

    minutes = (time.time() - t0) / 60
    print(f"\n[done] {minutes:.1f} min")

    if not best.exists():
        print("[ERROR] best.pt was not produced")
        return 1

    # ---- val only (test is Phase 9's job) --------------------------------- #
    m = YOLO(str(best)).val(data=str(data_dir / "data.yaml"), split="val",
                            imgsz=640, batch=8, device=0, verbose=False)
    summary = {
        "val": {"seg_map50": round(float(m.seg.map50), 6),
                "seg_map50_95": round(float(m.seg.map), 6),
                "seg_precision": round(float(m.seg.mp), 6),
                "seg_recall": round(float(m.seg.mr), 6),
                "box_map50": round(float(m.box.map50), 6),
                "box_map50_95": round(float(m.box.map), 6)},
        "baseline_val_box_map50": 0.00742,      # Phase 5, same split, same script
        "baseline_val_mask_map50": 0.00392,
        "selection_rule": "M4_TRAINING_PLAN.md §3.2 (val fitness only)",
        "ground_truth": "rectangle masks from bbox labels (decision D-03)",
    }
    (outdir / "val_summary.json").write_text(json.dumps(summary, indent=1))
    v = summary["val"]
    print(f"  val  box mAP@50 {v['box_map50']:.4f} (baseline 0.0074)   "
          f"mask mAP@50 {v['seg_map50']:.4f} (baseline 0.0039)")
    print(f"  -> {outdir / 'val_summary.json'}")
    print("  NOTE: test split intentionally NOT evaluated here (Phase 9).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
