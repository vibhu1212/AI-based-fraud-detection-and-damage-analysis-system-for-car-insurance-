import asyncio
import io

from PIL import Image

from app.api import modules


class _Upload:
    filename = "customer-name-phone-9876543210.jpg"
    content_type = "image/jpeg"

    def __init__(self, body: bytes):
        self.body = body

    async def read(self, limit: int = -1) -> bytes:
        return self.body if limit < 0 else self.body[:limit]


def _jpeg() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (24, 16), color=(40, 80, 120)).save(output, format="JPEG")
    return output.getvalue()


def test_module_upload_uses_anonymous_response_label_and_log(caplog, monkeypatch):
    monkeypatch.setattr(modules.settings, "DEBUG", True)
    monkeypatch.setattr(modules, "_dispatch", lambda *_args: {"status": "success"})

    result = asyncio.run(modules.process_module("M2", [_Upload(_jpeg())], model_select=None))

    assert result["filename"] == "image_1"
    assert "customer-name-phone-9876543210.jpg" not in caplog.text
