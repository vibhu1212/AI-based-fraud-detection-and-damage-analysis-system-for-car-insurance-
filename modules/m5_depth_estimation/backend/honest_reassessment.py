"""
M5 HONEST REASSESSMENT — Direct depth map analysis with real statistics.
No volume engine fallbacks. Directly reads actual model output arrays.
Designed for: Internal damage risk estimation from monocular depth maps.

Usage:
    cd /home/kartikay/Desktop/car\ detection
    python modules/m5_depth_estimation/backend/honest_reassessment.py
"""

import os, sys, time, json, gc
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from PIL import Image as PILImage

# ── Output dirs ────────────────────────────────────────────────────────────────
BASE    = Path(__file__).resolve().parents[3]
OUT_DIR = BASE / "modules" / "output" / "m5_reassessment"
VIS_DIR = OUT_DIR / "depth_maps"
GRID_DIR = OUT_DIR / "comparison_grids"
RISK_DIR = OUT_DIR / "internal_risk_maps"
for d in [OUT_DIR, VIS_DIR, GRID_DIR, RISK_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Test images ────────────────────────────────────────────────────────────────
IMG_DIR = BASE / "datasets" / "QuickShare_2603162320"
ALL_IMGS = sorted(IMG_DIR.glob("*.jpg"))
# Pick 5 diverse images
TEST_IMGS = [ALL_IMGS[i] for i in [0, 5, 12, 25, 42] if i < len(ALL_IMGS)]
print(f"[Setup] Test images: {[p.stem for p in TEST_IMGS]}")
print(f"[Setup] Device: {DEVICE}")

# ══════════════════════════════════════════════════════════════════════════════
#  REAL DEPTH STATISTICS — no fallbacks, directly from model output
# ══════════════════════════════════════════════════════════════════════════════

def compute_real_stats(depth_metric: np.ndarray, image_bgr: np.ndarray) -> dict:
    """
    Compute genuine statistics from a depth map for internal damage assessment.
    
    Key metrics for internal damage risk:
    - depth_range_m: Total scene depth range (larger = better scene understanding)
    - edge_sharpness: Laplacian energy of depth map (higher = sharper boundaries)
    - impact_zone_depth_m: Estimated depth at image center-third (likely hood/fender)
    - depth_variance: Variance of depth in impact zone (higher = more surface variation)
    - gradient_magnitude_mean: Mean gradient = surface curvature proxy
    - internal_risk_score: 0-1 composite score for internal damage likelihood
    """
    h, w = depth_metric.shape

    # Impact zone = center 40% of image (where damage tends to be in claim photos)
    iy1, iy2 = int(h*0.3), int(h*0.7)
    ix1, ix2 = int(w*0.25), int(w*0.75)
    impact_zone = depth_metric[iy1:iy2, ix1:ix2]

    # Full-image stats
    depth_range = float(depth_metric.max() - depth_metric.min())
    depth_mean  = float(depth_metric.mean())
    depth_std   = float(depth_metric.std())

    # Edge sharpness via Laplacian variance
    depth_uint8 = ((depth_metric - depth_metric.min()) /
                   (depth_metric.max() - depth_metric.min() + 1e-6) * 255).astype(np.uint8)
    lap_var = float(cv2.Laplacian(depth_uint8, cv2.CV_64F).var())

    # Gradient magnitude (surface curvature proxy)
    gx = cv2.Sobel(depth_metric, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth_metric, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    grad_mean = float(grad_mag.mean())
    grad_max  = float(grad_mag.max())

    # Impact zone stats
    iz_mean = float(impact_zone.mean())
    iz_std  = float(impact_zone.std())
    iz_range = float(impact_zone.max() - impact_zone.min())

    # Internal damage risk score (composite):
    # High risk = sharp depth edges in impact zone + high variance + large range
    # Normalize each component to 0-1 and combine
    sharpness_score  = min(1.0, lap_var / 5000.0)      # lap_var saturates ~5000
    variance_score   = min(1.0, iz_std / 2.0)           # std saturates ~2m
    range_score      = min(1.0, iz_range / 5.0)         # range saturates ~5m
    gradient_score   = min(1.0, grad_mean / 0.5)        # grad saturates ~0.5

    # Weighted combination — sharpness + variance most important for dent detection
    risk_score = (0.35 * sharpness_score +
                  0.30 * variance_score  +
                  0.20 * range_score     +
                  0.15 * gradient_score)

    return {
        "depth_range_m":          round(depth_range, 4),
        "depth_mean_m":           round(depth_mean, 4),
        "depth_std_m":            round(depth_std, 4),
        "edge_sharpness_lapvar":  round(lap_var, 2),
        "gradient_magnitude_mean": round(grad_mean, 6),
        "gradient_max":           round(grad_max, 4),
        "impact_zone_mean_m":     round(iz_mean, 4),
        "impact_zone_std_m":      round(iz_std, 4),
        "impact_zone_range_m":    round(iz_range, 4),
        "internal_risk_score":    round(risk_score, 4),
    }


def generate_internal_risk_heatmap(depth_metric: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    """
    Generate internal damage risk heatmap:
    High risk = high local depth gradient (curvature) + low absolute depth (close structures).
    Overlaid on original image.
    """
    h, w = depth_metric.shape
    gx = cv2.Sobel(depth_metric, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(depth_metric, cv2.CV_32F, 0, 1, ksize=5)
    curvature = np.sqrt(gx**2 + gy**2)

    # Invert depth: closer pixels = higher risk
    depth_inv = depth_metric.max() - depth_metric
    depth_inv_norm = (depth_inv - depth_inv.min()) / (depth_inv.max() - depth_inv.min() + 1e-6)

    curvature_norm = (curvature - curvature.min()) / (curvature.max() - curvature.min() + 1e-6)

    # Risk = combination of proximity and surface curvature
    risk = 0.5 * curvature_norm + 0.5 * depth_inv_norm
    risk_smooth = cv2.GaussianBlur(risk, (21, 21), 0)

    risk_uint8 = (risk_smooth * 255).clip(0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(risk_uint8, cv2.COLORMAP_HOT)

    # Blend with original
    orig_resized = cv2.resize(image_bgr, (w, h))
    blended = cv2.addWeighted(orig_resized, 0.45, heatmap, 0.55, 0)
    return blended


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL RUNNERS
# ══════════════════════════════════════════════════════════════════════════════

def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def run_depth_anything_v2(pil_img, model_id, model_cache={}):
    from transformers import AutoModelForDepthEstimation, AutoImageProcessor
    if model_id not in model_cache:
        print(f"  [Load] {model_id}")
        proc  = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(DEVICE).eval()
        model_cache[model_id] = (model, proc)
    model, proc = model_cache[model_id]

    inputs = {k: v.to(DEVICE) for k, v in proc(images=pil_img, return_tensors="pt").items()}
    with torch.no_grad():
        depth = model(**inputs).predicted_depth

    h, w = pil_img.size[1], pil_img.size[0]
    depth_np = torch.nn.functional.interpolate(
        depth.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy().astype(np.float32)
    return depth_np

def run_midas(pil_img, model_cache={}):
    from transformers import DPTForDepthEstimation, DPTImageProcessor
    mid = "Intel/dpt-hybrid-midas"
    if mid not in model_cache:
        print(f"  [Load] {mid}")
        proc  = DPTImageProcessor.from_pretrained(mid)
        model = DPTForDepthEstimation.from_pretrained(mid).to(DEVICE).eval()
        model_cache[mid] = (model, proc)
    model, proc = model_cache[mid]

    inputs = {k: v.to(DEVICE) for k, v in proc(images=pil_img, return_tensors="pt").items()}
    with torch.no_grad():
        depth = model(**inputs).predicted_depth

    h, w = pil_img.size[1], pil_img.size[0]
    depth_np = torch.nn.functional.interpolate(
        depth.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy().astype(np.float32)
    # MiDaS outputs inverse depth — invert it
    depth_np = 1.0 / (depth_np + 1e-6)
    return depth_np

def run_shape_from_shading(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    albedo = cv2.GaussianBlur(gray, (21, 21), 0)
    shading = gray / (albedo + 1e-5)
    shading = np.clip(shading, 0.2, 1.8)
    Ix = cv2.Sobel(shading, cv2.CV_32F, 1, 0, ksize=5)
    Iy = cv2.Sobel(shading, cv2.CV_32F, 0, 1, ksize=5)
    depth_proxy = np.cumsum(Ix, axis=1) + np.cumsum(Iy, axis=0)
    depth_proxy = cv2.GaussianBlur(depth_proxy, (15, 15), 0)
    d_min, d_max = depth_proxy.min(), depth_proxy.max()
    depth_norm = (depth_proxy - d_min) / (d_max - d_min + 1e-6)
    return (1.0 + (1.0 - depth_norm) * 3.0).astype(np.float32)

def run_epipolar_stereo(image_bgr):
    h, w = image_bgr.shape[:2]
    M = np.array([[1, 0, 8], [0, 1, 0]], dtype=np.float32)
    img2 = cv2.warpAffine(image_bgr, M, (w, h))
    g1 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    stereo_creator = getattr(cv2, "StereoSGBM_create", None) or cv2.StereoSGBM.create
    stereo = stereo_creator(
        minDisparity=0, numDisparities=64, blockSize=11,
        P1=8*3*121, P2=32*3*121,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=32
    )
    disp = stereo.compute(g1, g2).astype(np.float32) / 16.0
    disp[disp <= 0] = 0.1
    depth = 100.0 / (disp + 1e-5)
    depth = cv2.medianBlur(depth.astype(np.float32), 5)
    return depth.clip(0.5, 15.0)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

MODELS = [
    ("DAv2_Small",         "depth-anything/Depth-Anything-V2-Small-hf",              "neural"),
    ("DAv2_Base",          "depth-anything/Depth-Anything-V2-Base-hf",               "neural"),
    ("DAv2_Large",         "depth-anything/Depth-Anything-V2-Large-hf",              "neural"),
    ("DAv2_Metric",        "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf","metric_neural"),
    ("MiDaS_DPT",          "Intel/dpt-hybrid-midas",                                 "neural"),
    ("ShapeFromShading",   None,                                                      "classical"),
    ("EpipolarStereo",     None,                                                      "classical"),
]

results = {}   # model_name -> list of per-image stat dicts
timings = {}   # model_name -> list of ms

# Keep models in RAM across images for efficiency
dav2_cache = {}
midas_cache = {}

for model_name, model_id, kind in MODELS:
    print(f"\n{'='*60}")
    print(f"  MODEL: {model_name}  ({kind})")
    print(f"{'='*60}")
    results[model_name] = []
    timings[model_name] = []

    for img_path in TEST_IMGS:
        image_bgr = cv2.imread(str(img_path))
        pil_img   = PILImage.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

        t0 = time.time()
        try:
            if kind in ("neural", "metric_neural"):
                depth_m = run_depth_anything_v2(pil_img, model_id, dav2_cache) if (model_id and "depth-anything" in model_id) \
                          else run_midas(pil_img, midas_cache)
            elif model_name == "ShapeFromShading":
                depth_m = run_shape_from_shading(image_bgr)
            else:
                depth_m = run_epipolar_stereo(image_bgr)
        except Exception as e:
            print(f"  ✗ {img_path.stem}: FAILED — {e}")
            continue
        elapsed = (time.time() - t0) * 1000

        stats = compute_real_stats(depth_m, image_bgr)
        stats["image"]      = img_path.stem
        stats["latency_ms"] = round(elapsed, 1)

        results[model_name].append(stats)
        timings[model_name].append(elapsed)

        # Colorized depth map
        d_norm = (depth_m - depth_m.min()) / (depth_m.max() - depth_m.min() + 1e-6)
        colorized = cv2.applyColorMap((d_norm*255).astype(np.uint8), cv2.COLORMAP_TURBO)
        cv2.imwrite(str(VIS_DIR / f"{img_path.stem}_{model_name}.png"), colorized)

        # Internal risk heatmap
        risk_vis = generate_internal_risk_heatmap(depth_m, image_bgr)
        cv2.imwrite(str(RISK_DIR / f"{img_path.stem}_{model_name}_risk.png"), risk_vis)

        # Print real numbers
        print(f"  ✓ {img_path.stem} | {elapsed:.0f}ms | "
              f"range={stats['depth_range_m']:.3f}m | "
              f"lapvar={stats['edge_sharpness_lapvar']:.1f} | "
              f"iz_std={stats['impact_zone_std_m']:.4f} | "
              f"risk={stats['internal_risk_score']:.3f}")

    # Free large models between groups
    if model_name == "DAv2_Large":
        mid = "depth-anything/Depth-Anything-V2-Large-hf"
        if mid in dav2_cache:
            del dav2_cache[mid]
            clear_gpu()

# Save raw JSON results
with open(OUT_DIR / "honest_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n[Saved] {OUT_DIR / 'honest_results.json'}")


# ══════════════════════════════════════════════════════════════════════════════
#  PER-IMAGE COMPARISON GRIDS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Grid] Generating side-by-side comparison grids per image...")

for img_path in TEST_IMGS:
    stem = img_path.stem
    orig = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

    # Collect columns: original + each model's depth + risk
    n_models = len(MODELS)
    fig, axes = plt.subplots(2, n_models + 1, figsize=(4*(n_models+1), 8))
    fig.patch.set_facecolor("#0f1117")

    # Original image in both rows
    for row in range(2):
        ax = axes[row, 0]
        ax.imshow(orig)
        ax.set_title("Original\nDamage Photo", color="white", fontsize=9, fontweight="bold")
        ax.axis("off")

    for col, (model_name, _, kind) in enumerate(MODELS, start=1):
        # Row 0: Depth colorized
        depth_path = VIS_DIR / f"{stem}_{model_name}.png"
        risk_path  = RISK_DIR / f"{stem}_{model_name}_risk.png"

        ax_d = axes[0, col]
        ax_r = axes[1, col]

        if depth_path.exists():
            ax_d.imshow(cv2.cvtColor(cv2.imread(str(depth_path)), cv2.COLOR_BGR2RGB))
        else:
            ax_d.text(0.5, 0.5, "N/A", ha="center", va="center", color="white")
        ax_d.axis("off")

        # Find stats for this model+image
        model_stats = next(
            (s for s in results.get(model_name, []) if s["image"] == stem), None
        )
        if model_stats:
            title = (f"{model_name}\n"
                     f"risk={model_stats['internal_risk_score']:.3f} | "
                     f"lapvar={model_stats['edge_sharpness_lapvar']:.0f}\n"
                     f"iz_std={model_stats['impact_zone_std_m']:.3f}m | "
                     f"{model_stats['latency_ms']:.0f}ms")
            color = "#2ecc71" if model_stats["internal_risk_score"] > 0.4 else "#e74c3c"
        else:
            title = f"{model_name}\nFailed"
            color = "#e74c3c"

        ax_d.set_title(title, color=color, fontsize=7.5, fontweight="bold")

        # Row 1: Internal risk heatmap
        if risk_path.exists():
            ax_r.imshow(cv2.cvtColor(cv2.imread(str(risk_path)), cv2.COLOR_BGR2RGB))
            ax_r.set_title("Internal Risk Map", color="#f39c12", fontsize=7.5)
        else:
            ax_r.text(0.5, 0.5, "N/A", ha="center", va="center", color="white")
        ax_r.axis("off")

    plt.suptitle(f"M5 Depth Model Comparison — {stem}\n"
                 f"Row 1: Turbo Depth Colorization  |  Row 2: Internal Damage Risk Heatmap",
                 color="white", fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = GRID_DIR / f"{stem}_full_comparison.png"
    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✓ {out_path.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY RANKED TABLE
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Summary] Average stats per model:\n")
print(f"{'Model':<22} {'Avg Risk':>9} {'Avg LapVar':>11} {'Avg IZ_Std':>11} {'Avg Latency':>12}")
print("-" * 70)

summary = []
for model_name, _, kind in MODELS:
    rows = results.get(model_name, [])
    if not rows:
        continue
    avg_risk    = np.mean([r["internal_risk_score"] for r in rows])
    avg_lapvar  = np.mean([r["edge_sharpness_lapvar"] for r in rows])
    avg_iz_std  = np.mean([r["impact_zone_std_m"] for r in rows])
    avg_lat     = np.mean([r["latency_ms"] for r in rows])
    summary.append((model_name, avg_risk, avg_lapvar, avg_iz_std, avg_lat, kind))
    print(f"{model_name:<22} {avg_risk:>9.4f} {avg_lapvar:>11.1f} {avg_iz_std:>11.4f} {avg_lat:>11.1f}ms")

# Rank by internal risk score (higher = better for our use case)
summary_sorted = sorted(summary, key=lambda x: x[1], reverse=True)

print("\n[Ranking] Models by Internal Damage Risk Detection Score:")
for rank, (name, risk, lapvar, iz_std, lat, kind) in enumerate(summary_sorted, 1):
    print(f"  {rank}. {name:<22} score={risk:.4f}  kind={kind}")

# Save summary JSON
summary_data = {
    "ranked": [
        {"rank": i+1, "model": s[0], "avg_internal_risk_score": round(s[1], 4),
         "avg_edge_sharpness_lapvar": round(s[2], 2),
         "avg_impact_zone_depth_std_m": round(s[3], 4),
         "avg_latency_ms": round(s[4], 1), "kind": s[5]}
        for i, s in enumerate(summary_sorted)
    ]
}
with open(OUT_DIR / "model_ranking.json", "w") as f:
    json.dump(summary_data, f, indent=2)
print(f"\n[Done] All outputs in: {OUT_DIR}")
