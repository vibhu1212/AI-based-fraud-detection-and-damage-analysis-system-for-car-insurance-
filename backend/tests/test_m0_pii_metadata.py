import importlib.util
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "modules" / "m0_quality" / "pii_masker.py"
SPEC = importlib.util.spec_from_file_location("m0_pii_masker_under_test", MODULE_PATH)
pii_masker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(pii_masker)


@pytest.mark.parametrize(
    ("ocr_reader", "expected_flag", "expected_mode"),
    [
        (object(), True, "ocr_with_confidence_fallback"),
        (None, False, "character_structure_and_detector_confidence"),
    ],
)
def test_redaction_reports_actual_plate_validation_path(
    monkeypatch, ocr_reader, expected_flag, expected_mode
):
    monkeypatch.setattr(pii_masker, "detect_damage_regions", lambda image: [])
    monkeypatch.setattr(
        pii_masker,
        "detect_and_blur_faces",
        lambda image, damage: (image, [], 0, 0, []),
    )
    monkeypatch.setattr(
        pii_masker,
        "detect_and_blur_plates",
        lambda image, damage, original_image=None: (image, [], 0, 0, []),
    )
    monkeypatch.setattr(pii_masker, "_load_ocr_reader", lambda: ocr_reader)

    image = np.zeros((32, 32, 3), dtype=np.uint8)
    redacted, metadata = pii_masker.redact(image)

    assert np.array_equal(redacted, image)
    assert metadata["ocr_validated"] is expected_flag
    assert metadata["plate_validation_mode"] == expected_mode
