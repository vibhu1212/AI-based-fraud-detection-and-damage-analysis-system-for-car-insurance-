import cv2
import numpy as np
import pytest

from app.api.pipeline_api import _parse_module_list, _validate_upload


def _jpeg_bytes():
    ok, encoded = cv2.imencode(".jpg", np.full((32, 48, 3), 127, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def test_pipeline_upload_accepts_decodable_supported_image():
    assert _validate_upload(_jpeg_bytes(), "image/jpeg") == (48, 32)


@pytest.mark.parametrize("mime", [None, "image/svg+xml", "image/webp", "text/plain"])
def test_pipeline_upload_rejects_unsupported_declared_type(mime):
    with pytest.raises(ValueError, match="Only JPEG and PNG"):
        _validate_upload(_jpeg_bytes(), mime)


def test_pipeline_upload_rejects_mismatched_or_corrupted_image_bytes():
    with pytest.raises(ValueError, match="invalid or corrupted"):
        _validate_upload(b"not an image", "image/jpeg")


def test_pipeline_upload_enforces_byte_limit(monkeypatch):
    import app.api.pipeline_api as api

    monkeypatch.setattr(api, "MAX_FILE_SIZE_BYTES", 4)
    with pytest.raises(OverflowError, match="limit"):
        _validate_upload(b"12345", "image/jpeg")


def test_pipeline_upload_enforces_pixel_limit(monkeypatch):
    import app.api.pipeline_api as api

    monkeypatch.setattr(api, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ValueError, match="40 megapixel limit"):
        _validate_upload(_jpeg_bytes(), "image/jpeg")


def test_pipeline_module_selection_is_normalized_and_validated():
    assert _parse_module_list("m0, M3, m7") == ["M0", "M3", "M7"]
    assert _parse_module_list(None) is None


@pytest.mark.parametrize("modules", ["M0,,M2", "M0,M0", "M0,M8", "not-a-module"])
def test_pipeline_module_selection_rejects_invalid_ids(modules):
    with pytest.raises(ValueError):
        _parse_module_list(modules)
