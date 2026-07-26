## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.
## 2026-07-26 - Prevent CWE-502 in PyTorch Model Loading
**Vulnerability:** Multiple scripts were using `torch.load` without `weights_only=True`, which is a CWE-502 arbitrary code execution vulnerability.
**Learning:** PyTorch default serialization is insecure. Missing `weights_only=True` across scattered training and API scripts exposes the application to code execution if untrusted checkpoints are loaded.
**Prevention:** Always mandate `weights_only=True` in `torch.load` globally, including in local experimentation and training scripts, to guarantee safe deserialization.
