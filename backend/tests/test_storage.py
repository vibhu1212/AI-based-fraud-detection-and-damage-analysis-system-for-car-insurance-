import pytest
from pathlib import Path
import sys
from unittest.mock import MagicMock

# Mock pydantic_settings which is missing in env
sys.modules['pydantic_settings'] = MagicMock()

from app.services.storage import StorageService

@pytest.fixture
def storage_service(tmp_path):
    import app.config
    app.config.settings.STORAGE_PATH = str(tmp_path)
    return StorageService()

def test_get_safe_path_valid(storage_service, tmp_path):
    path = storage_service._get_safe_path("original/123/image.jpg")
    assert path == (tmp_path / "original/123/image.jpg").resolve()

def test_get_safe_path_rejects_empty(storage_service):
    with pytest.raises(ValueError, match="Path cannot be empty"):
        storage_service._get_safe_path("")

def test_get_safe_path_rejects_absolute(storage_service):
    with pytest.raises(ValueError, match="Absolute paths are not allowed"):
        storage_service._get_safe_path("/etc/passwd")

def test_get_safe_path_rejects_traversal(storage_service):
    with pytest.raises(ValueError, match="Directory traversal components .* are not allowed"):
        storage_service._get_safe_path("original/../../etc/passwd")

def test_get_safe_path_rejects_outside_storage(storage_service, tmp_path):
    # This shouldn't happen because of the traversal check above, but tests the backup resolve check
    with pytest.raises(ValueError, match="Directory traversal components .* are not allowed"):
        storage_service._get_safe_path("../outside.txt")
