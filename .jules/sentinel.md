## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Hardcoded Secret in BaseSettings Default
**Vulnerability:** A hardcoded default value for `JWT_SECRET_KEY` was provided in the `Settings` class (`BaseSettings`). If the `JWT_SECRET_KEY` environment variable is not set, the application would silently fall back to using this hardcoded string, leading to a critical security vulnerability where JWTs are signed with a known secret.
**Learning:** Pydantic `BaseSettings` will use the default value if an environment variable is absent. For sensitive configuration parameters like secret keys or API tokens, assigning a default value masks the missing environment variable and exposes the application.
**Prevention:** Never assign default values to sensitive configuration parameters in Pydantic `BaseSettings`. Declare them without defaults (e.g., `JWT_SECRET_KEY: str`) so the application crashes predictably on startup if the required environment variable is missing.
