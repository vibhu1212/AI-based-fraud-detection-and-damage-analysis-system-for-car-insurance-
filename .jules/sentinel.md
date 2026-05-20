## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Hardcoded Secrets in Pydantic Settings
**Vulnerability:** The `JWT_SECRET_KEY` in `backend/app/config.py` had a hardcoded default value (`"insurai-dev-secret-change-in-production"`). If the environment variable is missing in production, the app silently falls back to this known secret.
**Learning:** Pydantic `BaseSettings` will use default values if environment variables are not found. For sensitive keys, providing a default value creates a fallback that attackers can exploit to bypass authentication.
**Prevention:** Never assign default values to sensitive configuration parameters in `BaseSettings`. Declare them without defaults (e.g., `JWT_SECRET_KEY: str`) so the application immediately crashes on startup if the required environment variable is missing.
