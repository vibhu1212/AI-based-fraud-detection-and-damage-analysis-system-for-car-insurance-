## 2026-04-28 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI application used `allow_origin_regex=".*"` along with `allow_credentials=True` in its CORS configuration.
**Learning:** This overrides explicitly defined CORS whitelists and allows any origin to make authenticated cross-origin requests, potentially exposing user data to malicious sites.
**Prevention:** Rely on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` rather than accepting all origins through regex matching.
