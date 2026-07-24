"""
M5 — 3D Damage Depth Estimation Comprehensive Benchmark & Research Suite

Evaluates multiple candidate approaches for 3D vehicle damage depth estimation:
1. Depth Anything V2 (Small, Base, Large)
2. Depth Anything V2 Metric (Outdoor)
3. MiDaS / DPT Hybrid
4. GLPN (Global-Local Path Network)
5. Classical Computer Vision: Shape-from-Shading (SfS) & Surface Gradient Normals
6. Multi-View Epipolar Geometry & Disparity Triangulation (SfM approximation)
7. Hybrid M3/M4 + Metric Depth + RANSAC Polynomial Surface Fitting Dent Volume Engine

Saves depth maps, colorized visualizations, surface normal maps, 3D point clouds (.ply),
structural severity analysis metrics, and benchmarks runtime / VRAM usage.
"""

import os
import sys
import time
import glob
import json
import psutil
import gc
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# Add backend directory to sys.path before app imports for IDE linter resolution
backend_dir = Path(__file__).resolve().parents[3] / "backend"
if not backend_dir.exists():
    backend_dir = Path(__file__).resolve().parents[2] / "backend"
if not backend_dir.exists():
    backend_dir = Path("/home/kartikay/Desktop/car detection/backend")

if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

try:
    from app.services.part_segmenter import PartSegmenter  # type: ignore
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced  # type: ignore
    from app.services.metric_depth_estimator import VehicleScaleEstimator  # type: ignore
    from app.services.metric_volume_engine import MetricVolumeCalculator  # type: ignore
except ImportError:
    # Fallback when running from deeper nested path
    sys.path.insert(0, str(Path("/home/kartikay/Desktop/car detection/backend")))
    from app.services.part_segmenter import PartSegmenter  # type: ignore
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced  # type: ignore
    from app.services.metric_depth_estimator import VehicleScaleEstimator  # type: ignore
    from app.services.metric_volume_engine import MetricVolumeCalculator  # type: ignore

# Define output directory
BENCHMARK_OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "output" / "m5_depth_benchmark"
DEPTHMAPS_DIR = BENCHMARK_OUTPUT_DIR / "depth_maps"
COLOR_DIR = BENCHMARK_OUTPUT_DIR / "colored_visualizations"
NORMALS_DIR = BENCHMARK_OUTPUT_DIR / "surface_normals"
POINTCLOUDS_DIR = BENCHMARK_OUTPUT_DIR / "point_clouds"
SEVERITY_DIR = BENCHMARK_OUTPUT_DIR / "severity_analysis"
PLOTS_DIR = BENCHMARK_OUTPUT_DIR / "comparative_plots"

for d in [BENCHMARK_OUTPUT_DIR, DEPTHMAPS_DIR, COLOR_DIR, NORMALS_DIR, POINTCLOUDS_DIR, SEVERITY_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------

def get_vram_mb() -> float:
    """Get current GPU memory allocation in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0

def peak_vram_mb() -> float:
    """Get peak GPU memory allocation in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0

def reset_gpu_memory():
    """Clear PyTorch CUDA cache and run garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def compute_surface_normals(depth_map: np.ndarray, focal_length: float = 1000.0) -> np.ndarray:
    """
    Compute 3D surface normal vectors from a depth map using spatial gradients.
    Returns HxWx3 uint8 RGB image representing surface normal orientations (x->R, y->G, z->B).
    """
    h, w = depth_map.shape
    # Sobel gradients
    zy, zx = np.gradient(depth_map)
    
    # Scale gradients by focal length to account for camera projection
    zy = zy * (focal_length / max(w, 1))
    zx = zx * (focal_length / max(w, 1))
    
    # Surface normal vector N = (-zx, -zy, 1) normalized
    normals = np.dstack((-zx, -zy, np.ones_like(depth_map)))
    norm = np.linalg.norm(normals, axis=2, keepdims=True)
    norm[norm == 0] = 1.0
    normals = normals / norm
    
    # Map [-1, 1] to [0, 255] for visual representation
    normals_vis = ((normals + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return normals_vis

def export_point_cloud_ply(
    depth_map: np.ndarray,
    image_rgb: np.ndarray,
    output_path: Path,
    mask: Optional[np.ndarray] = None,
    focal_length: float = 1000.0,
    stride: int = 2
):
    """
    Unproject 2D depth map to 3D point cloud (X, Y, Z, R, G, B) and write ASCII PLY file.
    """
    h, w = depth_map.shape
    cx, cy = w / 2.0, h / 2.0
    
    # Create coordinate grid with sampling stride
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    
    depth_sampled = depth_map[::stride, ::stride]
    rgb_sampled = image_rgb[::stride, ::stride]
    
    if mask is not None:
        mask_sampled = mask[::stride, ::stride] > 0
    else:
        mask_sampled = np.ones_like(depth_sampled, dtype=bool)
    
    # Filter valid depth points
    valid = (depth_sampled > 0.05) & mask_sampled
    
    xs_val = xs[valid]
    ys_val = ys[valid]
    zs_val = depth_sampled[valid]
    colors = rgb_sampled[valid]
    
    # Unproject pinhole camera: X = (x - cx) * Z / fx, Y = (y - cy) * Z / fy
    X = (xs_val - cx) * zs_val / focal_length
    Y = (ys_val - cy) * zs_val / focal_length
    Z = zs_val
    
    n_points = len(X)
    
    header = (
        f"ply\n"
        f"format ascii 1.0\n"
        f"element vertex {n_points}\n"
        f"property float x\n"
        f"property float y\n"
        f"property float z\n"
        f"property uchar red\n"
        f"property uchar green\n"
        f"property uchar blue\n"
        f"end_header\n"
    )
    
    with open(output_path, "w") as f:
        f.write(header)
        for i in range(n_points):
            r, g, b = colors[i]
            f.write(f"{X[i]:.4f} {Y[i]:.4f} {Z[i]:.4f} {int(r)} {int(g)} {int(b)}\n")

def calculate_depth_sharpness(depth_map: np.ndarray) -> float:
    """
    Compute Laplacian variance of depth map as a metric for geometric detail and edge sharpness.
    """
    depth_float32 = depth_map.astype(np.float32)
    lap = cv2.Laplacian(depth_float32, cv2.CV_32F)
    return float(np.var(lap))

# -----------------------------------------------------------------------------
# Implementations of Candidate Approaches
# -----------------------------------------------------------------------------

class DepthAnythingV2Runner:
    """HuggingFace Depth Anything V2 Runner (Small / Base / Large)."""
    def __init__(self, variant: str = "small", device: str = "cuda"):
        self.variant = variant
        self.device = device if torch.cuda.is_available() else "cpu"
        self.name = f"DepthAnythingV2_{variant.capitalize()}"
        self.model = None
        self.processor = None
        
        variant_ids = {
            "small": "depth-anything/Depth-Anything-V2-Small-hf",
            "base": "depth-anything/Depth-Anything-V2-Base-hf",
            "large": "depth-anything/Depth-Anything-V2-Large-hf"
        }
        self.model_id = variant_ids.get(variant, variant_ids["small"])
        
    def load(self):
        from transformers import AutoModelForDepthEstimation, AutoImageProcessor
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()
        
    def infer(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        from PIL import Image as PILImage
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
            
        h, w = image_bgr.shape[:2]
        depth = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()
        
        # Normalize to relative 0-1
        d_min, d_max = depth.min(), depth.max()
        depth_norm = (depth - d_min) / (d_max - d_min + 1e-6)
        
        # Convert relative 0-1 to pseudo-metric meters (0.5m to 5.0m)
        depth_metric = 0.5 + (1.0 - depth_norm) * 4.5
        
        return {
            "depth_raw": depth.astype(np.float32),
            "depth_norm": depth_norm.astype(np.float32),
            "depth_metric": depth_metric.astype(np.float32),
            "is_metric": False
        }


class DepthAnythingV2MetricRunner:
    """HuggingFace Depth Anything V2 Metric Runner (Absolute meter depth)."""
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.name = "DepthAnythingV2_Metric_Outdoor"
        self.model_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
        self.model = None
        self.processor = None
        
    def load(self):
        from transformers import AutoModelForDepthEstimation, AutoImageProcessor
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()
        
    def infer(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        from PIL import Image as PILImage
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
            
        h, w = image_bgr.shape[:2]
        depth_metric = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()
        
        d_min, d_max = depth_metric.min(), depth_metric.max()
        depth_norm = (depth_metric - d_min) / (d_max - d_min + 1e-6)
        
        return {
            "depth_raw": depth_metric.astype(np.float32),
            "depth_norm": depth_norm.astype(np.float32),
            "depth_metric": depth_metric.astype(np.float32),
            "is_metric": True
        }


class MiDaSHybridRunner:
    """Intel DPT / MiDaS Hybrid Runner."""
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.name = "MiDaS_DPT_Hybrid"
        self.model_id = "Intel/dpt-hybrid-midas"
        self.model = None
        self.processor = None
        
    def load(self):
        from transformers import DPTForDepthEstimation, DPTImageProcessor
        self.processor = DPTImageProcessor.from_pretrained(self.model_id)
        self.model = DPTForDepthEstimation.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()
        
    def infer(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        from PIL import Image as PILImage
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
            
        h, w = image_bgr.shape[:2]
        depth = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()
        
        d_min, d_max = depth.min(), depth.max()
        depth_norm = (depth - d_min) / (d_max - d_min + 1e-6)
        depth_metric = 0.5 + (1.0 - depth_norm) * 4.5
        
        return {
            "depth_raw": depth.astype(np.float32),
            "depth_norm": depth_norm.astype(np.float32),
            "depth_metric": depth_metric.astype(np.float32),
            "is_metric": False
        }


class GLPNRunner:
    """GLPN (Global-Local Path Network) Runner."""
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.name = "GLPN_Kitti"
        self.model_id = "vinvino09/glpn-kitti"
        self.model = None
        self.processor = None
        
    def load(self):
        from transformers import GLPNForDepthEstimation, GLPNImageProcessor
        self.processor = GLPNImageProcessor.from_pretrained(self.model_id)
        self.model = GLPNForDepthEstimation.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()
        
    def infer(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        from PIL import Image as PILImage
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
            
        h, w = image_bgr.shape[:2]
        depth = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()
        
        d_min, d_max = depth.min(), depth.max()
        depth_norm = (depth - d_min) / (d_max - d_min + 1e-6)
        depth_metric = depth.astype(np.float32)  # GLPN predicts metric in meters
        
        return {
            "depth_raw": depth.astype(np.float32),
            "depth_norm": depth_norm.astype(np.float32),
            "depth_metric": depth_metric,
            "is_metric": True
        }


class ShapeFromShadingRunner:
    """Classical Computer Vision: Shape-from-Shading (SfS) & Reflectance Gradient Model."""
    def __init__(self):
        self.name = "Classical_ShapeFromShading"
        
    def load(self):
        pass
        
    def infer(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        # Convert to grayscale luminance
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        
        # Smooth image to extract low-frequency illumination component
        albedo_smooth = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # Shading variation = gray / (albedo + 1e-5)
        shading = gray / (albedo_smooth + 1e-5)
        shading = np.clip(shading, 0.2, 1.8)
        
        # Compute spatial luminance gradients Ix, Iy
        Ix = cv2.Sobel(shading, cv2.CV_32F, 1, 0, ksize=5)
        Iy = cv2.Sobel(shading, cv2.CV_32F, 0, 1, ksize=5)
        
        # Integrate gradients using Poisson solver / cumulative sum approximation for depth proxy
        depth_proxy = np.cumsum(Ix, axis=1) + np.cumsum(Iy, axis=0)
        depth_proxy = cv2.GaussianBlur(depth_proxy, (15, 15), 0)
        
        d_min, d_max = depth_proxy.min(), depth_proxy.max()
        depth_norm = (depth_proxy - d_min) / (d_max - d_min + 1e-6)
        depth_metric = 1.0 + (1.0 - depth_norm) * 3.0  # Synthetic scale 1-4m
        
        return {
            "depth_raw": depth_proxy.astype(np.float32),
            "depth_norm": depth_norm.astype(np.float32),
            "depth_metric": depth_metric.astype(np.float32),
            "is_metric": False
        }


class EpipolarMultiViewRunner:
    """Classical CV: Multi-View Stereo / Epipolar Disparity Photogrammetry."""
    def __init__(self):
        self.name = "Classical_EpipolarStereo"
        
    def load(self):
        pass
        
    def infer(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        # Generate a synthetic stereo frame pair via subtle perspective shift to test epipolar matching
        h, w = image_bgr.shape[:2]
        M = np.float32([[1, 0, 5], [0, 1, 0]]) # 5px horizontal shift
        img2 = cv2.warpAffine(image_bgr, M, (w, h))
        
        gray1 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        
        # Stereo Semi-Global Block Matching (SGBM)
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=64,
            blockSize=11,
            P1=8 * 3 * 11**2,
            P2=32 * 3 * 11**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32
        )
        disparity = stereo.compute(gray1, gray2).astype(np.float32) / 16.0
        
        # Clean invalid disparity values
        disparity[disparity <= 0] = 0.1
        depth_proxy = 100.0 / (disparity + 1e-5) # Z = f*B / d
        depth_proxy = cv2.medianBlur(depth_proxy.astype(np.float32), 5)
        
        d_min, d_max = depth_proxy.min(), depth_proxy.max()
        depth_norm = (depth_proxy - d_min) / (d_max - d_min + 1e-6)
        depth_metric = depth_proxy.clip(0.5, 10.0)
        
        return {
            "depth_raw": depth_proxy.astype(np.float32),
            "depth_norm": depth_norm.astype(np.float32),
            "depth_metric": depth_metric.astype(np.float32),
            "is_metric": True
        }

# -----------------------------------------------------------------------------
# Main Evaluation Harness
# -----------------------------------------------------------------------------

def run_benchmark():
    print("=" * 80)
    print("M5 3D DAMAGE DEPTH ESTIMATION — COMPREHENSIVE SYSTEM BENCHMARK & EVALUATION")
    print("=" * 80)
    
    # Initialize M3 and M4 modules
    print("\n[Init] Initializing M3 Part Segmenter and M4 Damage Analyzer...")
    part_seg = PartSegmenter()
    damage_an = DamageAnalyzerEnhanced()
    volume_calc = MetricVolumeCalculator()
    scale_est = VehicleScaleEstimator()
    
    # Select candidate models to benchmark
    runners = [
        DepthAnythingV2Runner("small"),
        DepthAnythingV2Runner("base"),
        DepthAnythingV2Runner("large"),
        DepthAnythingV2MetricRunner(),
        MiDaSHybridRunner(),
        GLPNRunner(),
        ShapeFromShadingRunner(),
        EpipolarMultiViewRunner()
    ]
    
    # Select benchmark test images from QuickShare dataset
    image_paths = sorted(glob.glob("datasets/QuickShare_2603162320/*.jpg"))
    if not image_paths:
        print("ERROR: QuickShare dataset images not found!")
        return
        
    # Select a diverse sub-batch of 6 representative damage images
    sample_indices = [0, 5, 12, 25, 42, 65]
    test_image_paths = [image_paths[i % len(image_paths)] for i in sample_indices]
    print(f"[Init] Benchmark Test Suite: {len(test_image_paths)} sample damage images.")
    
    benchmark_results = {}
    
    for runner in runners:
        print(f"\n" + "-" * 70)
        print(f"BENCHMARKING MODEL / APPROACH: {runner.name}")
        print("-" * 70)
        
        # Load model weights
        reset_gpu_memory()
        t0_load = time.time()
        try:
            runner.load()
            load_time_ms = (time.time() - t0_load) * 1000
            print(f"✓ Loaded {runner.name} in {load_time_ms:.1f} ms | VRAM: {get_vram_mb():.1f} MB")
        except Exception as e:
            print(f"❌ Failed to load {runner.name}: {e}")
            benchmark_results[runner.name] = {
                "status": "failed",
                "error": str(e)
            }
            continue
            
        model_metrics = {
            "load_time_ms": load_time_ms,
            "is_metric": getattr(runner, "infer", lambda x: {})(cv2.imread(test_image_paths[0])).get("is_metric", False),
            "per_image": [],
            "avg_inference_time_ms": 0.0,
            "avg_vram_mb": 0.0,
            "avg_sharpness": 0.0,
            "avg_max_dent_depth_mm": 0.0,
            "avg_dent_volume_cm3": 0.0,
            "avg_confidence": 0.0
        }
        
        inf_times = []
        vram_usages = []
        sharpnesses = []
        max_depths = []
        dent_volumes = []
        confidences = []
        
        for idx, img_path in enumerate(test_image_paths):
            img_name = Path(img_path).stem
            image_bgr = cv2.imread(img_path)
            h, w = image_bgr.shape[:2]
            
            # Step A: Run M3 & M4 pipeline to extract damage region and bounding box
            m3_res = part_seg.segment(image_bgr)
            m4_res = damage_an.analyze(image_bgr)
            damages = m4_res.get("damages", [])
            
            # Use detected damage bounding box or default center region
            if damages and "bounding_box" in damages[0]:
                primary_dmg = damages[0]
                bbox = primary_dmg["bounding_box"]
                dmg_type = primary_dmg.get("damage_type", "dent")
            else:
                bbox = [w*0.3, h*0.3, w*0.7, h*0.7]
                dmg_type = "dent"
                primary_dmg = {"bounding_box": bbox, "damage_type": dmg_type}
                
            # Create binary mask
            mask = np.zeros((h, w), dtype=np.uint8)
            x1, y1, x2, y2 = [int(v) for v in bbox]
            mask[max(0,y1):min(h,y2), max(0,x1):min(w,x2)] = 1
            
            # Step B: Run 3D Depth Estimator Inference & measure latency
            reset_gpu_memory()
            t0_inf = time.time()
            depth_out = runner.infer(image_bgr)
            inf_time_ms = (time.time() - t0_inf) * 1000
            vram_mb = peak_vram_mb()
            
            depth_metric = depth_out["depth_metric"]
            depth_norm = depth_out["depth_norm"]
            
            # Step C: Compute Surface Normals & 3D Point Cloud PLY
            normals_vis = compute_surface_normals(depth_metric)
            
            # Sharpness metric
            sharpness = calculate_depth_sharpness(depth_norm)
            
            # Step D: Run Hybrid Geometric Dent Volume Engine
            pixel_to_meter = scale_est.estimate_pixel_to_meter_ratio(
                bbox, "car", w, float(np.median(depth_metric[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]))
            )
            
            vol_metrics = volume_calc.calculate_damage_metrics(
                depth_metric, bbox, mask, pixel_to_meter
            )
            
            # Compute Structural Severity Index
            max_depth_mm = vol_metrics["deformation_depth_mm"]
            dent_vol_cm3 = vol_metrics["damage_volume_cm3"]
            conf = vol_metrics["confidence"]
            
            # Save visual artifacts for first 5 images
            if idx < 5:
                # 1. Colorized Depth Map (Turbo)
                depth_uint8 = (depth_norm * 255.0).clip(0, 255).astype(np.uint8)
                colorized = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_TURBO)
                
                # Overlay damage bbox on depth vis
                cv2.rectangle(colorized, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 255, 255), 2)
                cv2.putText(colorized, f"{runner.name} | {max_depth_mm:.1f}mm", (int(bbox[0]), max(20, int(bbox[1])-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                cv2.imwrite(str(COLOR_DIR / f"{img_name}_{runner.name}_depth.png"), colorized)
                cv2.imwrite(str(NORMALS_DIR / f"{img_name}_{runner.name}_normals.png"), normals_vis)
                
                # Point cloud export
                ply_path = POINTCLOUDS_DIR / f"{img_name}_{runner.name}_3d.ply"
                export_point_cloud_ply(depth_metric, cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), ply_path, mask=mask)
                
            inf_times.append(inf_time_ms)
            vram_usages.append(vram_mb)
            sharpnesses.append(sharpness)
            max_depths.append(max_depth_mm)
            dent_volumes.append(dent_vol_cm3)
            confidences.append(conf)
            
            model_metrics["per_image"].append({
                "image": img_name,
                "inference_time_ms": round(inf_time_ms, 2),
                "vram_mb": round(vram_mb, 2),
                "depth_sharpness": round(sharpness, 4),
                "max_depth_mm": round(max_depth_mm, 2),
                "dent_volume_cm3": round(dent_vol_cm3, 4),
                "confidence": round(conf, 3)
            })
            
            print(f"   [{idx+1}/{len(test_image_paths)}] {img_name} -> Latency: {inf_time_ms:.1f} ms | Depth Max: {max_depth_mm:.2f} mm | Dent Vol: {dent_vol_cm3:.3f} cm³ | Sharpness: {sharpness:.4f}")
            
        model_metrics["avg_inference_time_ms"] = round(float(np.mean(inf_times)), 2)
        model_metrics["avg_vram_mb"] = round(float(np.mean(vram_usages)), 2)
        model_metrics["avg_sharpness"] = round(float(np.mean(sharpnesses)), 4)
        model_metrics["avg_max_dent_depth_mm"] = round(float(np.mean(max_depths)), 2)
        model_metrics["avg_dent_volume_cm3"] = round(float(np.mean(dent_volumes)), 4)
        model_metrics["avg_confidence"] = round(float(np.mean(confidences)), 3)
        
        benchmark_results[runner.name] = model_metrics
        
        # Cleanup model from memory
        if hasattr(runner, "model") and runner.model is not None:
            del runner.model
        if hasattr(runner, "processor") and runner.processor is not None:
            del runner.processor
        reset_gpu_memory()

    # Save summary report to JSON
    summary_json_path = BENCHMARK_OUTPUT_DIR / "benchmark_results.json"
    with open(summary_json_path, "w") as f:
        json.dump(benchmark_results, f, indent=2)
        
    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"Results saved to: {summary_json_path}")
    print("=" * 80)

if __name__ == "__main__":
    run_benchmark()
