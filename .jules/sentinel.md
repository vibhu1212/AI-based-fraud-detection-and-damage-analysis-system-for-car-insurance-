## 2024-05-18 - Overly Permissive CORS Configuration with Credentials
**Vulnerability:** `allow_origin_regex=".*"` was used in FastAPI `CORSMiddleware` configuration alongside `allow_credentials=True`. This effectively allows any origin to make authenticated cross-origin requests, overriding the whitelist in `settings.CORS_ORIGINS`.
**Learning:** FastAPI's `allow_origin_regex` takes precedence or acts as a catch-all when configured, neutralizing origin whitelists and exposing APIs to CSRF and data theft from malicious sites when credentials are included.
**Prevention:** Never use `allow_origin_regex=".*"` with `allow_credentials=True` in CORS configurations. Always rely on an explicit whitelist of trusted origins defined in `settings.CORS_ORIGINS`.
