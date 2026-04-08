from app.services.storage import StorageService
import os
s = StorageService()

print(s._get_safe_path("foo/bar"))
try:
    print(s._get_safe_path("foo/../bar"))
except Exception as e:
    print(e)
print(s._get_safe_path("foo//bar"))
try:
    print(s._get_safe_path("/etc/passwd"))
except Exception as e:
    print(e)
