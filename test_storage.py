from backend.app.services.storage import storage_service
from unittest.mock import Mock
import io

print("Uploading test file...")
file = io.BytesIO(b"dummy data")
res = storage_service.upload_file(file, "original/test.txt")
print("Upload result:", res)

try:
    print("Testing traversal...")
    storage_service.upload_file(file, "../test.txt")
    print("WARNING: Traversal succeeded")
except ValueError as e:
    print("SUCCESS: Traversal caught -", e)
