## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Hardcoded Secret via Default Configuration Values
**Vulnerability:** The application's configuration model (`app/config.py`) defined a default value for `JWT_SECRET_KEY` ("insurai-dev-secret-change-in-production"). This created a critical vulnerability where if the environment variable wasn't set in production, the application would silently start and use the easily guessable hardcoded secret.
**Learning:** Default values for security-critical configuration parameters (like secret keys, passwords, API tokens) in Pydantic BaseSettings can inadvertently become hardcoded secrets if not explicitly overwritten.
**Prevention:** Never assign default values to sensitive configuration parameters in Pydantic models. Declare them without defaults (e.g., `JWT_SECRET_KEY: str`) so the application immediately crashes on startup if the required environment variables are missing, adhering to the "fail securely" principle.

## 2024-06-03 - PyTorch Deserialization (CWE-502)
**Vulnerability:** Global monkey-patching of torch.load to force weights_only=False exposed the application to arbitrary code execution.
**Learning:** YOLOv8 compatibility workarounds can introduce critical security risks by disabling default PyTorch security features.
**Prevention:** Never monkey-patch core deserialization functions to disable safety parameters. Always load PyTorch models with weights_only=True.
## 2024-11-06 - Prevent Arbitrary Code Execution in PyTorch Model Loading
**Vulnerability:** Found insecure model loading using torch.load without weights_only=True or explicitly setting it to False in training scripts.
**Learning:** PyTorch's default torch.load uses pickle, which can execute arbitrary code upon deserialization if loading untrusted models. This is a critical security vulnerability (CWE-502).
**Prevention:** Always enforce weights_only=True when using torch.load, even in local training scripts, to restrict deserialization to safe tensors only.
