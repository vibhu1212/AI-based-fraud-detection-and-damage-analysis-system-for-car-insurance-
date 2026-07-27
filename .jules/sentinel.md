## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.

## 2024-07-27 - Secure Model Loading
**Vulnerability:** Insecure deserialization in PyTorch model loading without weights_only=True (CWE-502)
**Learning:** Default torch.load behavior can execute arbitrary code from untrusted checkpoints.
**Prevention:** Always enforce weights_only=True globally for torch.load.
