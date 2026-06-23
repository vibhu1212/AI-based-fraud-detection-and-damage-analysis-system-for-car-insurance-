"""
M5 — 3D Gaussian Splatting Reconstructor (Multi-View Path).

Orchestrates the full multi-view 3D reconstruction pipeline:
    1. COLMAP SfM (via pycolmap) for camera pose estimation
    2. Depth Anything V2 per-view depth priors
    3. Nerfstudio Splatfacto training (3D Gaussian Splatting)
    4. Point cloud export (.ply)

This module is OPTIONAL — it requires pycolmap, nerfstudio, and an
NVIDIA GPU.  The M5 depth_estimator will gracefully skip this path
when these dependencies are not available.
"""
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np

from app.services.m5_config import GaussianSplatConfig, SPLAT_WORK_DIR, POINTCLOUD_DIR

logger = logging.getLogger(__name__)


class GaussianSplatReconstructor:
    """
    Multi-view 3D Gaussian Splatting reconstruction.

    Requires:
        - pycolmap (pip install pycolmap)
        - nerfstudio (pip install nerfstudio)
        - NVIDIA GPU with ≥6 GB VRAM
    """

    def __init__(self, work_dir: Optional[str] = None, device: str = "cuda"):
        self.work_dir = Path(work_dir) if work_dir else SPLAT_WORK_DIR
        self.device = device
        self._pycolmap = None
        self._nerfstudio_available = False

        self._check_dependencies()

    # ─── Dependency checks ──────────────────────────────────────────

    def _check_dependencies(self):
        """Check availability of pycolmap and nerfstudio."""
        try:
            import pycolmap  # type: ignore
            self._pycolmap = pycolmap
            logger.info("pycolmap available — SfM enabled")
        except ImportError:
            logger.debug(
                "pycolmap not installed — multi-view SfM unavailable. "
                "Install with: pip install pycolmap"
            )

        # Check nerfstudio CLI availability
        try:
            result = subprocess.run(
                ["ns-train", "--help"],
                capture_output=True, timeout=10,
            )
            self._nerfstudio_available = result.returncode == 0
            if self._nerfstudio_available:
                logger.info("nerfstudio available — Splatfacto training enabled")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            logger.debug(
                "nerfstudio not installed — 3DGS training unavailable. "
                "Install with: pip install nerfstudio"
            )

    def is_available(self) -> bool:
        """Whether the full 3DGS pipeline is runnable."""
        return self._pycolmap is not None and self._nerfstudio_available

    # ─── Public API ─────────────────────────────────────────────────

    def reconstruct(
        self,
        image_paths: List[str],
        depth_maps: Optional[List[np.ndarray]] = None,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        """
        Full 3D reconstruction pipeline.

        Args:
            image_paths: Paths to 3+ images of the same vehicle.
            depth_maps:  Optional per-view depth priors from Depth Anything V2.
            session_id:  Unique ID for this reconstruction session.

        Returns:
            dict with point_cloud_path, camera_poses, training_stats.
        """
        start = time.time()

        if not self.is_available():
            return {
                "status": "unavailable",
                "error": "pycolmap or nerfstudio not installed",
                "point_cloud_path": None,
                "inference_time_ms": 0,
            }

        if len(image_paths) < GaussianSplatConfig.MIN_VIEWS:
            return {
                "status": "insufficient_views",
                "error": f"Need ≥{GaussianSplatConfig.MIN_VIEWS} views, got {len(image_paths)}",
                "point_cloud_path": None,
                "inference_time_ms": 0,
            }

        # Set up working directory
        session_dir = self.work_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        image_dir = session_dir / "images"
        image_dir.mkdir(exist_ok=True)

        # Copy images to session directory
        import cv2  # type: ignore
        for i, path in enumerate(image_paths):
            src = Path(path)
            if src.exists():
                dst = image_dir / f"frame_{i:04d}{src.suffix}"
                shutil.copy2(str(src), str(dst))

        try:
            # Step 1: COLMAP SfM
            logger.info(f"[3DGS] Running COLMAP SfM on {len(image_paths)} images …")
            sfm_output = self._run_sfm(session_dir, image_dir)

            # Step 2: Process data for nerfstudio format
            logger.info("[3DGS] Processing data for Splatfacto …")
            data_dir = self._process_data(session_dir, image_dir)

            # Step 3: Train Splatfacto
            logger.info("[3DGS] Training Splatfacto …")
            model_dir = self._train_splatfacto(data_dir, session_id)

            # Step 4: Export point cloud
            logger.info("[3DGS] Exporting point cloud …")
            ply_path = self._export_pointcloud(model_dir, session_id)

            elapsed = round((time.time() - start) * 1000)

            return {
                "status": "success",
                "point_cloud_path": ply_path,
                "sfm_output": sfm_output,
                "model_dir": str(model_dir),
                "num_views": len(image_paths),
                "inference_time_ms": elapsed,
            }

        except Exception as e:
            logger.error(f"[3DGS] Reconstruction failed: {e}")
            return {
                "status": "error",
                "error": str(e),
                "point_cloud_path": None,
                "inference_time_ms": round((time.time() - start) * 1000),
            }

    # ─── Pipeline steps ─────────────────────────────────────────────

    def _run_sfm(self, session_dir: Path, image_dir: Path) -> Dict[str, Any]:
        """Run COLMAP SfM using pycolmap for camera pose estimation."""
        pycolmap = self._pycolmap
        assert pycolmap is not None

        db_path = session_dir / "database.db"
        sparse_dir = session_dir / "sparse"
        sparse_dir.mkdir(exist_ok=True)

        # Feature extraction
        pycolmap.extract_features(str(db_path), str(image_dir))

        # Feature matching
        pycolmap.match_exhaustive(str(db_path))

        # Incremental mapping
        maps = pycolmap.incremental_mapping(str(db_path), str(image_dir), str(sparse_dir))

        num_images_registered = 0
        num_points3d = 0
        if maps:
            best_map = maps[0] if isinstance(maps, list) else maps.get(0)
            if best_map is not None:
                num_images_registered = best_map.num_reg_images()
                num_points3d = best_map.num_points3D()

        return {
            "num_images_registered": num_images_registered,
            "num_points3d": num_points3d,
            "sparse_dir": str(sparse_dir),
        }

    def _process_data(self, session_dir: Path, image_dir: Path) -> Path:
        """Prepare data in nerfstudio format using ns-process-data."""
        output_dir = session_dir / "nerfstudio_data"

        cmd = [
            "ns-process-data", "images",
            "--data", str(image_dir),
            "--output-dir", str(output_dir),
            "--skip-colmap",  # We already ran COLMAP above
            "--colmap-model-path", str(session_dir / "sparse" / "0"),
        ]

        try:
            subprocess.run(cmd, capture_output=True, timeout=300, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            logger.warning(f"ns-process-data failed ({e}), using raw COLMAP output")
            output_dir = session_dir  # fallback: point at session root

        return output_dir

    def _train_splatfacto(self, data_dir: Path, session_id: str) -> Path:
        """Train a Splatfacto model using nerfstudio CLI."""
        output_dir = self.work_dir / "outputs" / session_id

        cmd = [
            "ns-train", "splatfacto",
            "--data", str(data_dir),
            "--output-dir", str(output_dir),
            "--max-num-iterations", str(GaussianSplatConfig.MAX_TRAIN_STEPS),
            "--viewer.quit-on-train-completion", "True",
            "--vis", "none",  # headless
        ]

        if GaussianSplatConfig.USE_DEPTH_PRIOR:
            cmd.extend(["--pipeline.model.depth-loss-mult", str(GaussianSplatConfig.DEPTH_LOSS_WEIGHT)])

        subprocess.run(cmd, capture_output=True, timeout=1800, check=True)

        # Find the config.yml in the output
        config_files = list(output_dir.rglob("config.yml"))
        if config_files:
            return config_files[0].parent
        return output_dir

    def _export_pointcloud(self, model_dir: Path, session_id: str) -> str:
        """Export trained Splatfacto model as a .ply point cloud."""
        POINTCLOUD_DIR.mkdir(parents=True, exist_ok=True)
        ply_output = POINTCLOUD_DIR / f"{session_id}_3dgs.ply"

        config_path = model_dir / "config.yml"
        if not config_path.exists():
            config_files = list(model_dir.rglob("config.yml"))
            config_path = config_files[0] if config_files else model_dir / "config.yml"

        cmd = [
            "ns-export", "gaussian-splat",
            "--load-config", str(config_path),
            "--output-dir", str(POINTCLOUD_DIR),
        ]

        try:
            subprocess.run(cmd, capture_output=True, timeout=300, check=True)

            # nerfstudio exports as "splat.ply" by default — rename
            default_ply = POINTCLOUD_DIR / "splat.ply"
            if default_ply.exists():
                default_ply.rename(ply_output)

        except Exception as e:
            logger.warning(f"ns-export failed: {e} — attempting manual PLY extraction")
            # Fallback: read checkpoint and extract Gaussian centres
            ply_output_str = self._manual_ply_export(model_dir, str(ply_output))
            if ply_output_str:
                return ply_output_str

        return str(ply_output)

    def _manual_ply_export(self, model_dir: Path, output_path: str) -> Optional[str]:
        """
        Fallback: extract Gaussian centres from a Splatfacto checkpoint
        and write a minimal PLY.
        """
        try:
            import torch  # type: ignore

            ckpt_files = list(model_dir.rglob("*.ckpt")) + list(model_dir.rglob("step-*.ckpt"))
            if not ckpt_files:
                return None

            # 🛡️ Sentinel: Enforce weights_only=True to prevent arbitrary code execution (CWE-502)
            ckpt = torch.load(str(ckpt_files[-1]), map_location="cpu", weights_only=True)
            # Splatfacto stores means as "gauss_params.means"
            state = ckpt.get("pipeline", ckpt)
            means = None
            for key in state:
                if "means" in key or "xyz" in key:
                    means = state[key].numpy()
                    break

            if means is None:
                return None

            # Write PLY
            n = len(means)
            header = (
                f"ply\nformat ascii 1.0\n"
                f"element vertex {n}\n"
                f"property float x\nproperty float y\nproperty float z\n"
                f"end_header\n"
            )
            with open(output_path, "w") as f:
                f.write(header)
                for pt in means:
                    f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n")

            return output_path

        except Exception as e:
            logger.warning(f"Manual PLY export failed: {e}")
            return None
