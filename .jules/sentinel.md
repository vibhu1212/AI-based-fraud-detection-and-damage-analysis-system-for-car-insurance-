## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.
## 2024-05-24 - Enforce weights_only=True in torch.load
**Vulnerability:** The application was using `torch.load` to load `.pt` checkpoint files without enforcing `weights_only=True`. This function relies on `pickle` for deserialization, which allows for arbitrary code execution (CWE-502) if an attacker provides a maliciously crafted model file.
**Learning:** This codebase frequently loads machine learning models (YOLO, EfficientNet) dynamically from disk (e.g. `checkpoints/best_google.pt`). The assumption that local checkpoints are safe can be bypassed in supply chain or file upload scenarios. PyTorch 2.x supports `weights_only=True` for safely loading state_dicts, optimizer states, and scheduler states.
**Prevention:** We must explicitly include `weights_only=True` in every `torch.load` call globally. The codebase has been audited and all identified instances in `classification_experiment` and `api/classification_experiment.py` have been patched.
