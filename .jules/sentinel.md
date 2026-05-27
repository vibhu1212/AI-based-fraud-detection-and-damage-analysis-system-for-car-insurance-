## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Hardcoded Secret via Default Configuration Values
**Vulnerability:** The application's configuration model (`app/config.py`) defined a default value for `JWT_SECRET_KEY` ("insurai-dev-secret-change-in-production"). This created a critical vulnerability where if the environment variable wasn't set in production, the application would silently start and use the easily guessable hardcoded secret.
**Learning:** Default values for security-critical configuration parameters (like secret keys, passwords, API tokens) in Pydantic BaseSettings can inadvertently become hardcoded secrets if not explicitly overwritten.
**Prevention:** Never assign default values to sensitive configuration parameters in Pydantic models. Declare them without defaults (e.g., `JWT_SECRET_KEY: str`) so the application immediately crashes on startup if the required environment variables are missing, adhering to the "fail securely" principle.
## 2024-05-30 - Insecure PyTorch Model Loading
**Vulnerability:** Global monkey-patching of torch.load to set weights_only=False for YOLO models.
**Learning:** This exposes the application to arbitrary code execution (CWE-502) if malicious model weights are loaded.
**Prevention:** Rely on default torch.load behavior (weights_only=True) and ensure model loading pathways do not override this security mechanism.
