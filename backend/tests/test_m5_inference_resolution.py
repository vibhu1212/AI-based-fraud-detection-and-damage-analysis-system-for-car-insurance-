import numpy as np

from app.services.service import MetricDepthEstimator


def test_m5_caps_long_edge_and_restores_source_resolution(monkeypatch):
    estimator = object.__new__(MetricDepthEstimator)
    estimator._ready = True
    estimator.device = "cpu"
    estimator.model_type = "depthpro"
    estimator.focal_length_px = None
    seen_shapes = []

    def fake_inference(image):
        seen_shapes.append(image.shape[:2])
        estimator.focal_length_px = 600.0
        return np.full(image.shape[:2], 4.0, dtype=np.float32)

    monkeypatch.setattr(estimator, "_infer_depthpro", fake_inference)
    monkeypatch.setattr(estimator, "_move_model_to", lambda _device: None)
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)

    result = estimator.estimate_metric_depth(image)

    assert seen_shapes == [(768, 1024)]
    assert result["depth_metric"].shape == (1200, 1600)
    assert result["inference_resolution"] == [768, 1024]
    assert result["focal_length_px"] == 600.0 * 1600 / 1024
