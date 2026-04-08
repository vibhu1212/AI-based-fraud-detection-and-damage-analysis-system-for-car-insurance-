from app.services.storage import StorageService
import io
import os

s = StorageService()

# Test upload
data = b"test content"
res = s.upload_file(io.BytesIO(data), "foo/bar/test.txt")
print(f"Upload success: {res['object_key'] == 'foo/bar/test.txt'}")

# Test download
path = s.download_file("foo/bar/test.txt")
print(f"Download success: {path is not None and path.exists()}")
with open(path, "rb") as f:
    print(f"Content correct: {f.read() == data}")

# Test traversal protection
try:
    s.upload_file(io.BytesIO(b"bad"), "../../../test.txt")
    print("Failed to block traversal in upload!")
except ValueError as e:
    print(f"Blocked traversal in upload: {e}")

try:
    s.download_file("/etc/passwd")
    print("Failed to block traversal in download!")
except ValueError as e:
    print(f"Blocked traversal in download: {e}")

try:
    s.file_exists("foo/../../../test.txt")
    print("Failed to block traversal in file_exists!")
except ValueError as e:
    print(f"Blocked traversal in file_exists: {e}")
