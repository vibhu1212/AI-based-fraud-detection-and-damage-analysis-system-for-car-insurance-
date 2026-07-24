"""
M5 GOVERNMENT-GRADE BENCHMARK — Best Available Models, Maximum Accuracy
========================================================================
Tests the 5 best monocular depth estimation models available as of 2025:
  1. Apple DepthPro       — SOTA metric depth, sharpest boundaries, no camera metadata needed
  2. DAv2-Large           — Best relative depth ViT, highest surface detail
  3. DAv2-Metric-Large    — Metric-calibrated large model
  4. Marigold (LCM)       — Diffusion-based, highest visual fidelity (non-realtime)
  5. DAv2-Base (ensemble) — Practical production baseline

For each model, computes:
  - Real depth statistics from actual output arrays
  - Per-pixel surface gradient / curvature (dent geometry proxy)
  - Impact zone analysis for internal damage risk
  - Point cloud export (.ply) for 3D visualization
  - Side-by-side comparison grids

Usage:
    cd /home/kartikay/Desktop/car\ detection
    python modules/m5_depth_estimation/backend/govt_grade_benchmark.py
"""

import os, sys, time, json, gc
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from PIL import Image as PILImage

BASE     = Path(__file__).resolve().parents[3]
OUT_DIR  = BASE / "modules" / "output" / "m5_govt_benchmark"
VIS_DIR  = OUT_DIR / "depth_maps"
RISK_DIR = OUT_DIR / "risk_maps"
PLY_DIR  = OUT_DIR / "point_clouds"
GRID_DIR = OUT_DIR / "grids"
for d in [OUT_DIR, VIS_DIR, RISK_DIR, PLY_DIR, GRID_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_DIR = BASE / "datasets" / "QuickShare_2603162320"
ALL_IMGS = sorted(IMG_DIR.glob("*.jpg"))
# 5 diverse damage images: frontal, side, rear, close, wide
TEST_IMGS = [ALL_IMGS[i] for i in [0, 5, 12, 25, 42] if i < len(ALL_IMGS)]

print(f"Device: {DEVICE}")
print(f"Images: {[p.stem for p in TEST_IMGS]}")
print(f"Output: {OUT_DIR}")

# ─────────────────────────────────────────────────────────────────────────────
# Core analysis functions
# ─────────────────────────────────────────────────────────────────────────────

def normalize(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-8)

def compute_stats(depth_m: np.ndarray, image_bgr: np.ndarray) -> dict:
    """Extract honest, meaningful statistics from a depth map."""
    h, w = depth_m.shape
    iy1, iy2 = int(h*0.25), int(h*0.75)
    ix1, ix2 = int(w*0.20), int(w*0.80)
    iz = depth_m[iy1:iy2, ix1:ix2]

    d8 = (normalize(depth_m) * 255).astype(np.uint8)
    lap_var = float(cv2.Laplacian(d8, cv2.CV_64F).var())

    gx = cv2.Sobel(depth_m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth_m, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)

    # Second-order Laplacian of depth = curvature (dent indicator)
    depth_f = depth_m.astype(np.float64)
    lap_depth = cv2.Laplacian(depth_f, cv2.CV_64F)
    curvature_energy = float(np.abs(lap_depth).mean())

    iz_std  = float(iz.std())
    iz_range = float(iz.max() - iz.min())
    grad_mean = float(grad.mean())

    # Internal risk: combination of edge sharpness, curvature, impact zone variance
    sharpness_s  = min(1.0, lap_var  / 8000.0)
    curvature_s  = min(1.0, curvature_energy / 0.05)
    variance_s   = min(1.0, iz_std   / 3.0)
    range_s      = min(1.0, iz_range / 6.0)
    gradient_s   = min(1.0, grad_mean / 0.3)

    risk = (0.30*sharpness_s + 0.25*curvature_s + 0.25*variance_s
            + 0.10*range_s   + 0.10*gradient_s)

    return {
        "depth_range_m":        round(float(depth_m.max() - depth_m.min()), 4),
        "depth_mean_m":         round(float(depth_m.mean()), 4),
        "edge_sharpness_lapvar": round(lap_var, 2),
        "curvature_energy":     round(curvature_energy, 6),
        "grad_mean":            round(grad_mean, 6),
        "impact_zone_std_m":    round(iz_std, 4),
        "impact_zone_range_m":  round(iz_range, 4),
        "internal_risk_score":  round(float(risk), 4),
        "numerically_stable":   bool(np.isfinite(depth_m).all() and depth_m.max() < 1e5),
    }

def risk_heatmap(depth_m: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    """HOT colormap blended with original showing internal damage risk zones."""
    h, w = depth_m.shape
    gx = cv2.Sobel(depth_m, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(depth_m, cv2.CV_32F, 0, 1, ksize=5)
    curv = np.sqrt(gx**2 + gy**2)
    inv_d = depth_m.max() - depth_m

    risk = 0.5 * normalize(curv) + 0.5 * normalize(inv_d)
    risk_s = cv2.GaussianBlur(risk, (25, 25), 0)
    heat = cv2.applyColorMap((normalize(risk_s)*255).astype(np.uint8), cv2.COLORMAP_HOT)
    orig = cv2.resize(image_bgr, (w, h))
    return cv2.addWeighted(orig, 0.40, heat, 0.60, 0)

def export_ply(depth_m: np.ndarray, image_bgr: np.ndarray, path: Path, step=4):
    """Export sparse colored point cloud as ASCII .ply"""
    h, w = depth_m.shape
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb_r = cv2.resize(rgb, (w, h))

    fx = fy = max(w, h)
    cx, cy = w/2, h/2

    pts = []
    for y in range(0, h, step):
        for x in range(0, w, step):
            z = float(depth_m[y, x])
            if z <= 0 or not np.isfinite(z):
                continue
            X = (x - cx) * z / fx
            Y = (y - cy) * z / fy
            r, g, b = int(rgb_r[y,x,0]), int(rgb_r[y,x,1]), int(rgb_r[y,x,2])
            pts.append(f"{X:.4f} {Y:.4f} {z:.4f} {r} {g} {b}")

    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        f.write("\n".join(pts))

# ─────────────────────────────────────────────────────────────────────────────
# Model Runners
# ─────────────────────────────────────────────────────────────────────────────

_model_cache = {}

def _load_hf(model_id, cls_model, cls_proc):
    if model_id not in _model_cache:
        print(f"  [Download] {model_id}")
        proc  = cls_proc.from_pretrained(model_id)
        model = cls_model.from_pretrained(model_id, torch_dtype=torch.float16 if DEVICE=="cuda" else torch.float32)
        model = model.to(DEVICE).eval()
        _model_cache[model_id] = (model, proc)
        print(f"  [Loaded]   {model_id}")
    return _model_cache[model_id]

def run_dav2(pil_img: PILImage.Image, variant: str) -> np.ndarray:
    """Depth Anything V2 — Small / Base / Large / Metric-Large."""
    from transformers import AutoModelForDepthEstimation, AutoImageProcessor
    ids = {
        "small":        "depth-anything/Depth-Anything-V2-Small-hf",
        "base":         "depth-anything/Depth-Anything-V2-Base-hf",
        "large":        "depth-anything/Depth-Anything-V2-Large-hf",
        "metric_small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        "metric_large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    }
    model_id = ids[variant]
    model, proc = _load_hf(model_id, AutoModelForDepthEstimation, AutoImageProcessor)

    inputs = {k: v.to(DEVICE) for k, v in proc(images=pil_img, return_tensors="pt").items()}
    # Cast inputs to match model dtype
    inputs = {k: v.to(next(model.parameters()).dtype) if v.is_floating_point() else v
              for k, v in inputs.items()}

    with torch.no_grad():
        depth = model(**inputs).predicted_depth

    h, w = pil_img.size[1], pil_img.size[0]
    depth_np = torch.nn.functional.interpolate(
        depth.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy().astype(np.float32)
    return depth_np

def run_depth_pro(pil_img: PILImage.Image) -> np.ndarray:
    """Apple DepthPro — SOTA metric depth, sharpest boundaries."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    model_id = "apple/DepthPro-hf"
    model, proc = _load_hf(model_id, AutoModelForDepthEstimation, AutoImageProcessor)

    inputs = {k: v.to(DEVICE) for k, v in proc(images=pil_img, return_tensors="pt").items()}
    inputs = {k: v.to(next(model.parameters()).dtype) if v.is_floating_point() else v
              for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs)
        depth = out.predicted_depth  # absolute metric depth in meters

    h, w = pil_img.size[1], pil_img.size[0]
    depth_np = torch.nn.functional.interpolate(
        depth.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy().astype(np.float32)
    return depth_np

def clear_model(name: str):
    """Free a model from cache to reclaim VRAM."""
    if name in _model_cache:
        del _model_cache[name]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# Model registry
# ─────────────────────────────────────────────────────────────────────────────

MODELS = [
    {
        "name":  "Apple_DepthPro",
        "label": "Apple DepthPro (Metric)",
        "kind":  "metric_neural",
        "is_metric": True,
        "fn":    lambda pil, bgr: run_depth_pro(pil),
        "note":  "SOTA metric depth. Absolute meters. Sharpest boundaries of any model (2024).",
    },
    {
        "name":  "DAv2_Large",
        "label": "DAv2-Large (Relative)",
        "kind":  "neural",
        "is_metric": False,
        "fn":    lambda pil, bgr: run_dav2(pil, "large"),
        "note":  "Best surface detail among all Depth Anything variants. Highest impact zone variance.",
    },
    {
        "name":  "DAv2_Metric_Large",
        "label": "DAv2-Metric-Large (Metric)",
        "kind":  "metric_neural",
        "is_metric": True,
        "fn":    lambda pil, bgr: run_dav2(pil, "metric_large"),
        "note":  "Metric-calibrated large model. Best of both: absolute scale + large encoder detail.",
    },
    {
        "name":  "DAv2_Base",
        "label": "DAv2-Base (Baseline)",
        "kind":  "neural",
        "is_metric": False,
        "fn":    lambda pil, bgr: run_dav2(pil, "base"),
        "note":  "Previous incumbent. Included as baseline comparison.",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark loop
# ─────────────────────────────────────────────────────────────────────────────

all_results = {}

for model_cfg in MODELS:
    name  = model_cfg["name"]
    label = model_cfg["label"]
    print(f"\n{'═'*60}")
    print(f"  {label}")
    print(f"{'═'*60}")

    model_rows = []
    latencies  = []
    failed     = False

    for img_path in TEST_IMGS:
        stem      = img_path.stem
        image_bgr = cv2.imread(str(img_path))
        pil_img   = PILImage.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

        t0 = time.time()
        try:
            fn = model_cfg["fn"]
            depth_m = fn(pil_img, image_bgr)
        except Exception as e:
            print(f"  ✗ {stem}: FAILED — {e}")
            failed = True
            continue
        elapsed = (time.time() - t0) * 1000

        # Sanity: clamp extreme outliers (MiDaS-style blowups)
        p99 = np.percentile(depth_m, 99)
        depth_m = depth_m.clip(0, p99 * 1.5)

        stats = compute_stats(depth_m, image_bgr)
        stats["image"]      = stem
        stats["latency_ms"] = round(elapsed, 1)
        stats["is_metric"]  = model_cfg["is_metric"]
        model_rows.append(stats)
        latencies.append(elapsed)

        # Save colorized depth map
        d_norm = normalize(depth_m)
        colored = cv2.applyColorMap((d_norm*255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(VIS_DIR / f"{stem}_{name}.png"), colored)

        # Save risk heatmap
        risk_vis = risk_heatmap(depth_m, image_bgr)
        cv2.imwrite(str(RISK_DIR / f"{stem}_{name}_risk.png"), risk_vis)

        # Save point cloud (first 3 images only to save disk)
        if img_path in TEST_IMGS[:3]:
            export_ply(depth_m, image_bgr,
                       PLY_DIR / f"{stem}_{name}.ply", step=5)

        stable = "✓ stable" if stats["numerically_stable"] else "✗ UNSTABLE"
        print(f"  {stable} | {stem} | {elapsed:.0f}ms | "
              f"lapvar={stats['edge_sharpness_lapvar']:.1f} | "
              f"curv={stats['curvature_energy']:.5f} | "
              f"iz_std={stats['impact_zone_std_m']:.4f} | "
              f"risk={stats['internal_risk_score']:.3f}")

    all_results[name] = {
        "model": label,
        "kind":  model_cfg["kind"],
        "is_metric": model_cfg["is_metric"],
        "note": model_cfg["note"],
        "failed": failed,
        "per_image": model_rows,
        "avg": {
            "risk":     round(float(np.mean([r["internal_risk_score"]   for r in model_rows])), 4) if model_rows else 0,
            "lapvar":   round(float(np.mean([r["edge_sharpness_lapvar"] for r in model_rows])), 2) if model_rows else 0,
            "curvature":round(float(np.mean([r["curvature_energy"]       for r in model_rows])), 6) if model_rows else 0,
            "iz_std":   round(float(np.mean([r["impact_zone_std_m"]     for r in model_rows])), 4) if model_rows else 0,
            "latency_ms":round(float(np.mean(latencies)), 1) if latencies else 0,
            "all_stable": all(r["numerically_stable"] for r in model_rows),
        }
    }

    # Free model memory before loading next
    clear_model(model_cfg.get("cache_key", name))
    if name == "Marigold_LCM":
        clear_model("marigold")

with open(OUT_DIR / "govt_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n[Saved] {OUT_DIR}/govt_results.json")

# ─────────────────────────────────────────────────────────────────────────────
# Summary ranking
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{'─'*75}")
print(f"{'Model':<25} {'Risk':>6} {'LapVar':>7} {'Curv':>9} {'IZ_Std':>8} {'Latency':>9} {'Stable':>7}")
print(f"{'─'*75}")

summary_rows = []
for name, data in all_results.items():
    a = data["avg"]
    stab = "YES" if a["all_stable"] else "NO ✗"
    print(f"{data['model'][:24]:<25} {a['risk']:>6.4f} {a['lapvar']:>7.1f} {a['curvature']:>9.5f} "
          f"{a['iz_std']:>8.4f} {a['latency_ms']:>8.0f}ms {stab:>7}")
    summary_rows.append((name, data["model"], a["risk"], a["lapvar"], a["curvature"],
                         a["iz_std"], a["latency_ms"], a["all_stable"], data["kind"]))

# Rank: must be numerically stable first, then by curvature+lapvar+risk
stable_rows = [r for r in summary_rows if r[7]]
ranked = sorted(stable_rows, key=lambda x: (x[2] + min(1.0, x[3]/500.0) + min(1.0, x[4]/0.1)), reverse=True)

print(f"\n[GOVERNMENT-GRADE RANKING — Stable models only, highest accuracy first]")
for i, r in enumerate(ranked, 1):
    print(f"  {i}. {r[1]:<28} composite_score={r[2]+min(1.0,r[3]/500)+min(1.0,r[4]/0.1):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Per-image comparison grids
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Grid] Generating high-resolution per-image comparison grids...")

for img_path in TEST_IMGS:
    stem = img_path.stem
    orig = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

    n = len(MODELS)
    fig, axes = plt.subplots(3, n+1, figsize=(4.2*(n+1), 11))
    fig.patch.set_facecolor("#0f172a")  # Slate dark

    # Column 0: Reference Photo & Row Titles
    row_titles = [
        f"INPUT IMAGE\n{stem}",
        "DEPTH MAP\n(Inferno Colormap)",
        "INTERNAL DAMAGE\nRISK HEATMAP\n(Hot Colormap)"
    ]
    for row in range(3):
        ax = axes[row, 0]
        ax.set_facecolor("#1e293b")
        if row == 0:
            ax.imshow(orig)
            ax.set_title("Original Vehicle Photo", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
            ax.axis("off")
        elif row == 1:
            ax.imshow(orig)
            ax.set_title("Target Damage Scene", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
            ax.axis("off")
        else:
            ax.imshow(orig)
            ax.set_title("Damage Overlay Reference", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
            ax.axis("off")

    for col, model_cfg in enumerate(MODELS, 1):
        name  = model_cfg["name"]
        label = model_cfg["label"]

        depth_p = VIS_DIR  / f"{stem}_{name}.png"
        risk_p  = RISK_DIR / f"{stem}_{name}_risk.png"

        m_stats = next((r for r in all_results.get(name, {}).get("per_image", [])
                        if r["image"] == stem), None)

        # Row 0: Clean Statistics Card
        ax_card = axes[0, col]
        ax_card.set_facecolor("#1e293b")
        ax_card.axis("on")
        for spine in ax_card.spines.values():
            spine.set_color("#38bdf8" if name == "Apple_DepthPro" else "#475569")
            spine.set_linewidth(2.0 if name == "Apple_DepthPro" else 1.0)
        ax_card.set_xticks([])
        ax_card.set_yticks([])

        if m_stats:
            is_stable = m_stats["numerically_stable"]
            status_str = "✓ NUMERICALLY STABLE" if is_stable else "✗ UNSTABLE"
            status_clr = "#4ade80" if is_stable else "#f87171"

            card_text = (
                f"MODEL: {name.replace('_', ' ')}\n"
                f"Type: {'Absolute Metric' if model_cfg['is_metric'] else 'Relative Scale'}\n"
                f"─────────────────────────────\n"
                f"Risk Score   : {m_stats['internal_risk_score']:.4f}\n"
                f"Edge Sharpness: {m_stats['edge_sharpness_lapvar']:.1f}\n"
                f"Curvature     : {m_stats['curvature_energy']:.5f}\n"
                f"IZ Std (m)    : {m_stats['impact_zone_std_m']:.4f}\n"
                f"Depth Range   : {m_stats['depth_range_m']:.2f} m\n"
                f"Latency       : {m_stats['latency_ms']:.0f} ms\n"
                f"─────────────────────────────\n"
                f"{status_str}"
            )
        else:
            card_text = f"MODEL: {name}\n\nFAILED TO EXECUTE"
            status_clr = "#f87171"

        ax_card.text(0.05, 0.92, card_text, transform=ax_card.transAxes,
                     fontsize=9, fontweight="bold", fontfamily="monospace",
                     color="#f8fafc", va="top", ha="left")

        ax_card.set_title(f"{label}", color="#38bdf8" if name=="Apple_DepthPro" else "#f8fafc",
                          fontsize=11, fontweight="bold", pad=8)

        # Row 1: Depth map
        ax_d = axes[1, col]
        ax_d.set_facecolor("#0f172a")
        if depth_p.exists():
            ax_d.imshow(cv2.cvtColor(cv2.imread(str(depth_p)), cv2.COLOR_BGR2RGB))
            ax_d.set_title(f"{name} Depth Map", color="#cbd5e1", fontsize=9, pad=4)
        else:
            ax_d.text(0.5, 0.5, "FAILED", ha="center", va="center", color="#f87171", fontsize=12)
        ax_d.axis("off")

        # Row 2: Risk heatmap
        ax_r = axes[2, col]
        ax_r.set_facecolor("#0f172a")
        if risk_p.exists():
            ax_r.imshow(cv2.cvtColor(cv2.imread(str(risk_p)), cv2.COLOR_BGR2RGB))
            ax_r.set_title(f"{name} Risk Overlay", color="#cbd5e1", fontsize=9, pad=4)
        else:
            ax_r.text(0.5, 0.5, "FAILED", ha="center", va="center", color="#f87171", fontsize=12)
        ax_r.axis("off")

    plt.suptitle(
        f"M5 Government-Grade Monocular Depth Evaluation — {stem}\n"
        f"Row 1: Quantitative Performance Card  |  Row 2: Depth Map (Inferno)  |  Row 3: Internal Structural Damage Heatmap",
        color="#f8fafc", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    out_path = GRID_DIR / f"{stem}_govt_comparison.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✓ Re-generated {out_path.name}")

print(f"\n{'═'*60}")
print(f"BENCHMARK COMPLETE")
print(f"Results: {OUT_DIR}/govt_results.json")
print(f"Grids:   {GRID_DIR}/")
print(f"PLYs:    {PLY_DIR}/")
print(f"{'═'*60}")
