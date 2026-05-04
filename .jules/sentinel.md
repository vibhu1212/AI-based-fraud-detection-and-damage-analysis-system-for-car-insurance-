## 2026-04-23 - [CORS] Insecure allow_origin_regex with allow_credentials
**Vulnerability:** The application's CORS policy was configured with `allow_origin_regex=".*"` alongside `allow_credentials=True`. This effectively overrides the whitelist in `settings.CORS_ORIGINS` and allows any arbitrary origin to make authenticated cross-origin requests, leading to potential Cross-Site Request Forgery (CSRF) or data exfiltration.
**Learning:** Using a wildcard regex `.*` for origins when credentials (like cookies or auth headers) are permitted creates a critical vulnerability.
**Prevention:** Never use `allow_origin_regex=".*"` with `allow_credentials=True`. Always rely on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS`.
