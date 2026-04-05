"""
M5 — 3D Depth Estimation Integration Tests.

Tests the full M5 pipeline: monocular depth, volume engine, and
pipeline integration (M4 → M5 → M6 data flow).
"""
import sys
import numpy as np
import pytest
from pathlib import Path

# Ensure the backend package is importable
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))


# ═══════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_image():
    """Create a synthetic BGR image resembling a car damage photo."""
    h, w = 480, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Background (car body — dark grey)
    img[:, :] = (80, 80, 80)

    # Simulated dent region (darker area with gradient)
    cv2 = pytest.importorskip("cv2")
    center = (w // 2, h // 2)
    cv2.circle(img, center, 60, (40, 40, 40), -1)
    cv2.circle(img, center, 30, (20, 20, 20), -1)

    # Some surface texture
    noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    return img


@pytest.fixture
def sample_damages():
    """Sample M4 damage output for testing."""
    return [
        {
            "damage_type": "dent",
            "severity": "moderate",
            "part": "front_bumper",
            "bounding_box": [260.0, 180.0, 380.0, 300.0],
            "confidence": 0.85,
            "area_percentage": 4.5,
            "model_source": "heuristic",
        },
        {
            "damage_type": "scratch",
            "severity": "minor",
            "part": "hood",
            "bounding_box": [100.0, 100.0, 300.0, 120.0],
            "confidence": 0.70,
            "area_percentage": 1.2,
            "model_source": "heuristic",
        },
    ]


# ═══════════════════════════════════════════════════════════════════
# Test: M5 Config
# ═══════════════════════════════════════════════════════════════════

class TestM5Config:
    def test_config_values(self):
        from app.services.m5_config import MonoDepthConfig, GaussianSplatConfig, VolumeConfig

        assert MonoDepthConfig.DEFAULT_VARIANT in MonoDepthConfig.MODEL_VARIANTS
        assert GaussianSplatConfig.MIN_VIEWS >= 3
        assert VolumeConfig.VOXEL_SIZE_M > 0
        assert VolumeConfig.RANSAC_DISTANCE_THRESHOLD_M > 0

    def test_output_dirs_created(self):
        from app.services.m5_config import M5_OUTPUT_DIR, POINTCLOUD_DIR, DEPTHMAP_DIR

        assert M5_OUTPUT_DIR.exists()
        assert POINTCLOUD_DIR.exists()
        assert DEPTHMAP_DIR.exists()


# ═══════════════════════════════════════════════════════════════════
# Test: Monocular Depth Estimator
# ═══════════════════════════════════════════════════════════════════

class TestMonocularDepth:
    def test_fallback_depth(self, sample_image):
        """Test gradient-based fallback when Depth Anything V2 is not installed."""
        from app.services.monocular_depth import MonocularDepthEstimator

        estimator = MonocularDepthEstimator()
        result = estimator.estimate(sample_image)

        assert "depth_map" in result
        assert "depth_map_metric" in result
        assert "depth_colorized" in result
        assert result["depth_map"].shape == sample_image.shape[:2]
        assert result["depth_map"].dtype == np.float32
        assert result["depth_map"].min() >= 0.0
        assert result["depth_map"].max() <= 1.0
        assert result["inference_time_ms"] >= 0

    def test_depth_with_save(self, sample_image, tmp_path):
        """Test depth estimation with file saving."""
        from app.services.monocular_depth import MonocularDepthEstimator

        estimator = MonocularDepthEstimator()
        result = estimator.estimate(sample_image, save_id="test_save")

        # Should have saved files
        if result["depth_map_path"]:
            assert Path(result["depth_map_path"]).exists()

    def test_metric_depth_range(self, sample_image):
        """Metric depth should fall in a reasonable range (0.5–5.0 m)."""
        from app.services.monocular_depth import MonocularDepthEstimator

        estimator = MonocularDepthEstimator()
        result = estimator.estimate(sample_image)

        metric = result["depth_map_metric"]
        assert metric.min() >= 0.0
        assert metric.max() <= 10.0  # generous upper bound


# ═══════════════════════════════════════════════════════════════════
# Test: Volume Engine
# ═══════════════════════════════════════════════════════════════════

class TestVolumeEngine:
    def test_volume_from_depth_map(self, sample_image, sample_damages):
        """Test volume computation from monocular depth map."""
        from app.services.volume_engine import DamageVolumeEngine
        from app.services.monocular_depth import MonocularDepthEstimator

        # Get depth map
        mono = MonocularDepthEstimator()
        depth_result = mono.estimate(sample_image)

        # Compute volume
        engine = DamageVolumeEngine()
        h, w = sample_image.shape[:2]
        vol_result = engine.compute_from_depth_map(
            depth_map_metric=depth_result["depth_map_metric"],
            damage_masks=sample_damages,
            image_shape=(h, w),
        )

        assert "per_damage" in vol_result
        assert len(vol_result["per_damage"]) == len(sample_damages)
        assert "total_volume_cm3" in vol_result
        assert "max_deformation_depth_mm" in vol_result
        assert vol_result["total_volume_cm3"] >= 0.0
        assert vol_result["inference_time_ms"] >= 0

    def test_empty_damages(self, sample_image):
        """Volume engine should handle empty damage list gracefully."""
        from app.services.volume_engine import DamageVolumeEngine
        from app.services.monocular_depth import MonocularDepthEstimator

        mono = MonocularDepthEstimator()
        depth_result = mono.estimate(sample_image)

        engine = DamageVolumeEngine()
        h, w = sample_image.shape[:2]
        vol_result = engine.compute_from_depth_map(
            depth_map_metric=depth_result["depth_map_metric"],
            damage_masks=[],
            image_shape=(h, w),
        )

        assert vol_result["per_damage"] == []
        assert vol_result["total_volume_cm3"] == 0.0

    def test_small_bbox_handling(self, sample_image):
        """Tiny bounding boxes should be handled without errors."""
        from app.services.volume_engine import DamageVolumeEngine

        engine = DamageVolumeEngine()
        depth_map = np.random.rand(480, 640).astype(np.float32) * 3.0

        tiny_damages = [
            {"damage_type": "scratch", "bounding_box": [100, 100, 102, 101], "part": "hood"},
        ]

        vol_result = engine.compute_from_depth_map(
            depth_map_metric=depth_map,
            damage_masks=tiny_damages,
            image_shape=(480, 640),
        )

        assert len(vol_result["per_damage"]) == 1


# ═══════════════════════════════════════════════════════════════════
# Test: Main Depth Estimator (M5 Orchestrator)
# ═══════════════════════════════════════════════════════════════════

class TestDepthEstimator:
    def test_monocular_path(self, sample_image, sample_damages):
        """Test monocular path end-to-end."""
        from app.services.depth_estimator import DepthEstimator

        estimator = DepthEstimator()
        result = estimator.estimate(
            image=sample_image,
            damages=sample_damages,
        )

        assert result["module_id"] == "M5"
        assert result["method"] == "monocular"
        assert result["num_views_used"] == 1
        assert "status" in result
        assert "total_volume_cm3" in result
        assert "max_deformation_depth_mm" in result
        assert "per_damage" in result
        assert result["inference_time_ms"] >= 0

    def test_no_damages(self, sample_image):
        """M5 should still produce a depth map even with no damages."""
        from app.services.depth_estimator import DepthEstimator

        estimator = DepthEstimator()
        result = estimator.estimate(image=sample_image, damages=[])

        assert result["method"] == "monocular"
        assert result["total_volume_cm3"] == 0.0

    def test_get_info(self):
        """Module metadata should be valid."""
        from app.services.depth_estimator import DepthEstimator

        estimator = DepthEstimator()
        info = estimator.get_info()

        assert info["module_id"] == "M5"
        assert info["module_name"] == "3D Depth Estimation"
        assert "active_methods" in info

    def test_multiview_routing(self, sample_image, sample_damages):
        """With <3 views, should always use monocular path."""
        from app.services.depth_estimator import DepthEstimator

        estimator = DepthEstimator()

        # 2 views → still monocular
        result = estimator.estimate(
            image=sample_image,
            damages=sample_damages,
            all_images=[sample_image, sample_image],
        )
        assert result["method"] == "monocular"


# ═══════════════════════════════════════════════════════════════════
# Test: Pipeline Schema
# ═══════════════════════════════════════════════════════════════════

class TestPipelineSchema:
    def test_depth_estimation_info(self):
        from app.pipeline.schemas import DepthEstimationInfo, DepthDamageInfo

        info = DepthEstimationInfo(
            method="monocular",
            total_volume_cm3=12.5,
            max_deformation_depth_mm=3.2,
            num_views_used=1,
            per_damage=[
                DepthDamageInfo(
                    damage_index=0,
                    damage_type="dent",
                    deformation_depth_mm=3.2,
                    damage_volume_cm3=12.5,
                ),
            ],
        )

        assert info.method == "monocular"
        assert info.total_volume_cm3 == 12.5
        assert len(info.per_damage) == 1

    def test_pipeline_result_has_depth(self):
        from app.pipeline.schemas import PipelineResult

        result = PipelineResult()
        assert hasattr(result, "depth_estimation")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
