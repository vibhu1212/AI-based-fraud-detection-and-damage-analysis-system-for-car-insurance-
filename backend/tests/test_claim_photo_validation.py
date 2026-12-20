import io

import pytest
from PIL import Image

from app.api import claims


def _image_bytes(format_name: str = "JPEG", size: tuple[int, int] = (24, 16)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, color=(40, 80, 120)).save(output, format=format_name)
    return output.getvalue()


def test_claim_photo_accepts_matching_image_and_mime():
    assert claims._validate_claim_photo(_image_bytes(), "image/jpeg") == (24, 16)
    assert claims._validate_claim_photo(_image_bytes("PNG"), "image/png") == (24, 16)


def test_claim_photo_rejects_mime_that_does_not_match_image_data():
    with pytest.raises(ValueError, match="does not match"):
        claims._validate_claim_photo(_image_bytes("PNG"), "image/jpeg")


def test_claim_photo_rejects_oversized_content():
    with pytest.raises(OverflowError, match="10 MB"):
        claims._validate_claim_photo(b"x" * (claims.MAX_FILE_SIZE + 1), "image/jpeg")


def test_claim_photo_rejects_excessive_pixel_dimensions(monkeypatch):
    monkeypatch.setattr(claims, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ValueError, match="configured pixel limit"):
        claims._validate_claim_photo(_image_bytes(size=(20, 20)), "image/jpeg")
