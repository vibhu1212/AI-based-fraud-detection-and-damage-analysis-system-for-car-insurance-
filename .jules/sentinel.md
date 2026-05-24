## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2025-03-05 - Hardcoded Secrets in Configuration Defaults
**Vulnerability:** A hardcoded `JWT_SECRET_KEY` was present as a default value in `backend/app/config.py` using Pydantic `BaseSettings`. If the environment variable isn't set, the app falls back to a known, insecure secret, leading to authentication bypass.
**Learning:** Default values in configuration classes (like Pydantic `BaseSettings`) can act as a fallback for sensitive secrets, creating a critical vulnerability where developers think it's secure but actually it's relying on the code's default string.
**Prevention:** Sensitive keys like `JWT_SECRET_KEY` must have NO default value in the `BaseSettings` class definition (e.g., `JWT_SECRET_KEY: str`). This enforces explicit configuration via `.env` or system environment variables, causing the app to fail-fast on startup if the secret is missing.
