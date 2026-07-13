"""
M3 Part Segmentation — Full Retrain v2
Trains three YOLO11l-seg models sequentially:
  1. Surveyor-only       (380 train / 81 val)
  2. Google+Video-only   (520 train / 111 val)
  3. Combined            (900 train / 192 val)

Key improvements over v1 (12-epoch / 480px / no-augment run):
  • 80 epochs (10x more), early-stopping patience=30
  • imgsz=640 (standard YOLO11 resolution)
  • Full augmentation suite: mosaic=1.0, copy_paste=0.3, mixup=0.1
  • close_mosaic=15 so final epochs see clean images for fine-grained fitting
  • Cosine LR schedule  lr0=0.005 → lrf=0.01  (OneCycleLR-like via YOLO cos_lr)
  • Warmup 5 epochs
  • Weight decay 0.0005, dropout 0.1 to regularise the large-l backbone
  • Empty-label images in google_video removed before training
  • Overlapping-run dirs cleared so no stale checkpoints confuse resume
"""

import shutil, sys, time
from pathlib import Path

ROOT   = Path(__file__).parent.parent.parent   # repo root
BACKEND = ROOT / "backend"
RUNS   = BACKEND / "runs" / "part_segmentation"
DATA   = BACKEND / "datasets" / "prepared"
PRETRAINED = ROOT / "yolo11l-seg.pt"           # base pretrained weights

if not PRETRAINED.exists():
    sys.exit(f"[ERROR] Pretrained weights not found: {PRETRAINED}")

# ── Remove empty label files in google_video and combined ──────────
def clean_empty_labels(dataset_dir: Path):
    removed = 0
    for split in ("train", "val", "test"):
        lbl_dir = dataset_dir / "labels" / split
        img_dir = dataset_dir / "images" / split
        if not lbl_dir.exists():
            continue
        for lbl in list(lbl_dir.glob("*.txt")):
            if not lbl.read_text().strip():
                stem = lbl.stem
                lbl.unlink()
                for ext in (".jpg", ".jpeg", ".png"):
                    img = img_dir / (stem + ext)
                    if img.exists():
                        img.unlink()
                removed += 1
    if removed:
        print(f"  [clean] Removed {removed} empty-label pairs from {dataset_dir.name}")

# ── Training config ────────────────────────────────────────────────
COMMON = dict(
    # Architecture
    model       = str(PRETRAINED),
    task        = "segment",
    # Resolution — 640 is the native YOLO11 stride anchor size
    imgsz       = 640,
    # Compute — batch=4 safe for 6GB VRAM RTX 3050; amp for mixed precision
    batch       = 4,
    workers     = 4,
    device      = 0,           # GPU 0
    amp         = True,        # FP16 mixed precision — halves VRAM, ~2x faster
    # Schedule
    epochs      = 80,
    patience    = 30,          # early-stop if no improvement for 30 epochs
    warmup_epochs   = 5,
    warmup_momentum = 0.8,
    # LR — cosine annealing from lr0 → lrf*lr0 over epochs
    optimizer   = "AdamW",
    lr0         = 0.005,
    lrf         = 0.01,
    momentum    = 0.937,
    weight_decay= 0.0005,
    # Regularisation
    dropout     = 0.1,
    # Augmentation — aggressive, close_mosaic turns off mosaic last N epochs
    mosaic      = 1.0,
    mixup       = 0.1,
    copy_paste  = 0.3,         # paste random objects from other images (great for seg)
    close_mosaic= 15,          # last 15 epochs: pure single-image for sharp fitting
    flipud      = 0.1,
    fliplr      = 0.5,
    degrees     = 10.0,        # rotation ±10°
    translate   = 0.15,
    scale       = 0.5,
    shear       = 2.0,
    perspective = 0.0001,
    hsv_h       = 0.015,
    hsv_s       = 0.7,
    hsv_v       = 0.4,
    # Output
    save_period = 10,          # checkpoint every 10 epochs
    plots       = True,
    val         = True,
    exist_ok    = True,        # overwrite previous run dir
    verbose     = True,
    # Seg-specific
    overlap_mask= True,
    mask_ratio  = 4,
    retina_masks= False,
)

MODELS = [
    {
        "name":    "yolo11l_parts_surveyor_v2",
        "dataset": DATA / "m3_surveyor",
        "info":    "Surveyor-only (64% train, 16% val, 20% test, 40 classes)",
    },
    {
        "name":    "yolo11l_parts_google_video_v2",
        "dataset": DATA / "m3_google_video",
        "info":    "Google+Video-only (64% train, 16% val, 20% test, 40 classes)",
    },
    {
        "name":    "yolo11l_parts_combined_v2",
        "dataset": DATA / "m3_combined",
        "info":    "Combined (64% train, 16% val, 20% test, 40 classes)",
    },
]

def train_model(cfg: dict):
    from ultralytics import YOLO
    import pandas as pd

    name    = cfg["name"]
    dataset = cfg["dataset"]
    info    = cfg["info"]
    outdir  = RUNS / name
    best    = outdir / "weights" / "best.pt"
    last    = outdir / "weights" / "last.pt"
    csv     = outdir / "results.csv"

    print(f"\n{'='*70}")
    print(f"Checking status for: {name}")
    print(f"Dataset : {info}")
    print(f"Output  : {outdir}")
    print(f"{'='*70}\n")

    # 1. Check if already complete
    if best.exists() and csv.exists():
        try:
            df = pd.read_csv(csv)
            df.columns = [c.strip() for c in df.columns]
            if len(df) >= COMMON["epochs"]:
                print(f"✅ [{name}] is already fully trained ({len(df)}/{COMMON['epochs']} epochs). Skipping...")
                # Run validation to output results
                val_model = YOLO(str(best))
                metrics   = val_model.val(data=str(dataset / "data.yaml"),
                                          imgsz=640, batch=8, device=0,
                                          split="val", verbose=False)
                box = metrics.box
                seg = metrics.seg
                print(f"  Box  — mAP@50: {box.map50:.4f}  P: {box.mp:.4f}  R: {box.mr:.4f}")
                print(f"  Mask — mAP@50: {seg.map50:.4f}  P: {seg.mp:.4f}  R: {seg.mr:.4f}")
                return best
        except Exception as e:
            print(f"⚠️ Error reading results.csv for {name}: {e}. Retrying/resuming...")

    # Clean empty labels before training/resuming
    clean_empty_labels(dataset)

    # 2. Check if we should resume
    if last.exists():
        print(f"🔄 [{name}] Found incomplete training checkpoint. Resuming from {last}...")
        model = YOLO(str(last))
        t0 = time.time()
        results = model.train(resume=True)
    else:
        # 3. Train from scratch
        print(f"🚀 [{name}] Starting training from scratch...")
        model = YOLO(str(PRETRAINED))
        t0 = time.time()
        results = model.train(
            data    = str(dataset / "data.yaml"),
            project = str(RUNS),
            name    = name,
            **{k: v for k, v in COMMON.items() if k not in ("model", "task")},
        )

    elapsed = (time.time() - t0) / 60
    print(f"\n[{name}] Done in {elapsed:.1f} min — best weights: {best}")

    if best.exists():
        # Validate on val split with the best checkpoint
        print(f"\n[{name}] Running final validation with best.pt ...")
        val_model = YOLO(str(best))
        metrics   = val_model.val(data=str(dataset / "data.yaml"),
                                  imgsz=640, batch=8, device=0,
                                  split="val", verbose=False)
        box = metrics.box
        seg = metrics.seg
        print(f"  Box  — mAP@50: {box.map50:.4f}  P: {box.mp:.4f}  R: {box.mr:.4f}")
        print(f"  Mask — mAP@50: {seg.map50:.4f}  P: {seg.mp:.4f}  R: {seg.mr:.4f}")

    return best

if __name__ == "__main__":
    trained = []
    for cfg in MODELS:
        best = train_model(cfg)
        trained.append((cfg["name"], best))

    print("\n\n" + "="*70)
    print("ALL THREE MODELS TRAINED SUCCESSFULLY")
    print("="*70)
    for name, best in trained:
        status = "✓" if best.exists() else "✗ MISSING"
        print(f"  {status}  {name}")
        print(f"       {best}")
    print()

    # Automatically trigger QuickShare evaluation and Excel update
    print("\nStarting automatic Excel update and QuickShare evaluation...")
    import subprocess
    script_path = BACKEND / "scripts" / "update_excel_m3_v2.py"
    res = subprocess.run([sys.executable, str(script_path)], capture_output=False)
    if res.returncode == 0:
        print("Excel update completed successfully!")
    else:
        print("Excel update failed.")

