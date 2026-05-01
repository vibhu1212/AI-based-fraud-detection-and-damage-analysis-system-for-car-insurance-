## 2025-02-21 - Remove overly permissive CORS regex

**Vulnerability:** The FastAPI application used `allow_origin_regex=".*"` in combination with `allow_credentials=True` within its `CORSMiddleware` configuration. This overrides explicit origin whitelists and allows any origin to make authenticated cross-origin requests, leading to potential Cross-Site Request Forgery (CSRF) or unauthorized data access if session tokens/credentials are used.

**Learning:** When configuring CORS with FastAPI, it's critical to realize that `allow_origin_regex=".*"` acts identically to `allow_origins=["*"]` but bypasses FastAPI's built-in safeguard that normally throws an error when `allow_origins=["*"]` is combined with `allow_credentials=True`. This creates a silent but severe security misconfiguration.

**Prevention:** Never use `allow_origin_regex=".*"` with `allow_credentials=True`. Always rely on an explicit whitelist of trusted origins defined in the application's configuration (e.g., `settings.CORS_ORIGINS`) to ensure only authorized domains can make authenticated requests.
