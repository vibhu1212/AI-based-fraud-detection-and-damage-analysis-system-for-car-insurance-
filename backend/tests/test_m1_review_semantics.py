import numpy as np
import pytest
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.m1_fraud.service import FraudDetector


@pytest.fixture(autouse=True)
def reset_model_cache():
    FraudDetector.reset_cache()
    yield
    FraudDetector.reset_cache()


def test_m1_reports_uncalibrated_review_index_not_fraud_probability():
    detector = FraudDetector()
    image = np.zeros((128, 192, 3), dtype=np.uint8)
    result = detector.analyze(image, image_bytes=None)

    assert 0.0 <= result["fraud_score"] <= 1.0
    assert result["fraud_probability"] is None
    assert result["score_semantics"] == "uncalibrated_review_index"
    assert result["fraud_type"] == "manual_review_indicators"
    if (REPO_ROOT / "backend" / "models" / "ngiml_casia2_effnet.pt").is_file():
        assert result["model_runtime"]["model_loaded"] is True
        assert result["manipulation_localization"]["response_mean"] >= 0.0
    else:
        assert result["model_runtime"]["fallback_active"] is True
        assert result["method"] == "ela_heuristic"


def test_m1_localization_checkpoint_runs_when_lfs_asset_is_present():
    model_path = REPO_ROOT / "backend" / "models" / "ngiml_casia2_effnet.pt"
    if not model_path.is_file():
        pytest.skip("M1 checkpoint is omitted by the source-only CI job")
    detector = FraudDetector()
    result = detector.analyze(np.zeros((128, 192, 3), dtype=np.uint8), image_bytes=None)
    assert result["model_runtime"]["model_name"] == "NGIML CASIA2 EfficientNet"
    assert result["model_runtime"]["fallback_active"] is False
    assert result["manipulation_localization"]["response_mean"] >= 0.0
    assert result["decision_factors"]["model_signal"] is not None


def test_m1_rejects_empty_image():
    detector = FraudDetector()
    with pytest.raises(ValueError, match="Image is empty"):
        detector.analyze(np.empty((0, 0, 3), dtype=np.uint8), image_bytes=None)


def test_m1_missing_checkpoint_is_reported_as_heuristic_fallback(monkeypatch, tmp_path):
    missing = tmp_path / "ngiml_casia2_effnet.pt"
    monkeypatch.setenv("FRAUD_DETECTOR_MODEL_PATH", str(missing))
    detector = FraudDetector()

    status = detector.get_runtime_status()
    assert detector.model is None
    assert status["runtime_mode"] == "heuristic_only"
    assert status["fallback_active"] is True
    assert status["expected_model_path"] == str(missing)
