from app.services.storage import StorageService
import io

s = StorageService()
try:
    s.upload_file(io.BytesIO(b"test"), "foo/bar")
except Exception as e:
    print(e)
