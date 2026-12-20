import io
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.m1_fraud.exif_analyzer import ExifAnalyzer


def test_exif_analysis_returns_presence_indicators_without_raw_personal_values():
    image = Image.new("RGB", (32, 24), color=(40, 80, 120))
    exif = Image.Exif()
    exif[271] = "PrivateCameraMake"
    exif[272] = "PrivateCameraModel"
    exif[305] = "Adobe Photoshop PrivateEditorName"
    exif[36867] = "2026:12:20 10:11:12"
    payload = io.BytesIO()
    image.save(payload, format="JPEG", exif=exif)

    result = ExifAnalyzer().analyze(payload.getvalue())

    serialized = repr(result)
    for private_value in (
        "PrivateCameraMake",
        "PrivateCameraModel",
        "PrivateEditorName",
        "2026:12:20 10:11:12",
    ):
        assert private_value not in serialized
    assert result["metadata"]["Capture timestamp"] == "present"
    assert result["metadata"]["GPS coordinates"] == "not found"
    assert result["signals"]["edited_with_software"] is True
    assert all("PrivateEditorName" not in anomaly for anomaly in result["anomalies"])
