"""
M5 — 3D Depth Estimation Configuration.

Centralised constants for the monocular-depth, 3D Gaussian Splatting,
and damage-volume quantification sub-systems.
"""
from pathlib import Path

# ── Directory layout ────────────────────────────────────────────────
BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent  # backend/
MODELS_DIR = BACKEND_ROOT / "models"
STORAGE_DIR = BACKEND_ROOT / "storage"
M5_OUTPUT_DIR = STORAGE_DIR / "m5_outputs"
POINTCLOUD_DIR = M5_OUTPUT_DIR / "pointclouds"
DEPTHMAP_DIR = M5_OUTPUT_DIR / "depthmaps"
SPLAT_WORK_DIR = M5_OUTPUT_DIR / "splat_workspace"

# Create output directories
for _d in (M5_OUTPUT_DIR, POINTCLOUD_DIR, DEPTHMAP_DIR, SPLAT_WORK_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ── Monocular depth (Depth Anything V2) ────────────────────────────
class MonoDepthConfig:
    """Settings for the Depth Anything V2 monocular estimator."""

    # HuggingFace model IDs — pick the variant that matches your VRAM budget.
    #   Small  ≈ 1.5 GB VRAM   |   Base ≈ 2.5 GB   |   Large ≈ 4 GB
    MODEL_VARIANTS = {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "base": "depth-anything/Depth-Anything-V2-Base-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
    }
    DEFAULT_VARIANT = "small"  # Start small; switch to "large" when GPU allows

    DEVICE = "auto"  # "auto" → CUDA if available, else CPU

    # Relative-to-metric conversion defaults
    # Typical Indian car wheel diameter ≈ 600–650 mm
    DEFAULT_REFERENCE_SIZE_M = 0.63  # metres (avg wheel diameter)

    # Depth-map colourmap for visualisation
    COLORMAP = "inferno"  # matplotlib colourmap name


# ── 3D Gaussian Splatting (multi-view path) ─────────────────────────
class GaussianSplatConfig:
    """Settings for the COLMAP SfM + Nerfstudio Splatfacto path."""

    # Minimum number of input views required to enter the 3DGS path
    MIN_VIEWS = 3

    # COLMAP SfM settings
    SFM_FEATURE_TYPE = "sift"       # SIFT is the most robust
    SFM_MATCHER_TYPE = "exhaustive"  # Good for small image sets (<50)

    # Splatfacto training
    MAX_TRAIN_STEPS = 7_000         # Good quality in ~5–8 min on RTX 3060+
    USE_DEPTH_PRIOR = True          # Feed Depth Anything priors into GS loss
    DEPTH_LOSS_WEIGHT = 0.5         # Weight of depth-supervision term

    # Export
    EXPORT_FORMAT = "ply"           # Point-cloud format


# ── Volume engine ───────────────────────────────────────────────────
class VolumeConfig:
    """Settings for the damage-volume quantification engine."""

    # Voxel down-sampling resolution for point clouds (metres)
    VOXEL_SIZE_M = 0.0005  # 0.5 mm

    # RANSAC reference-surface fitting
    RANSAC_DISTANCE_THRESHOLD_M = 0.002   # 2 mm
    RANSAC_MIN_POINTS = 100
    RANSAC_N_ITERATIONS = 1_000

    # B-spline surface smoothing order
    BSPLINE_DEGREE = 3

    # Minimum deformation depth to count as damage (mm)
    MIN_DEFORMATION_DEPTH_MM = 0.5

    # Default camera intrinsics (for phones — overridden if EXIF is available)
    DEFAULT_FOCAL_LENGTH_PX = 1000.0  # Reasonable for a typical phone camera
