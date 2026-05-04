## 2024-04-19 - Overly Permissive CORS Configuration
**Vulnerability:** The application was configured with `allow_origin_regex=".*"` and `allow_credentials=True` in its CORS middleware. This effectively bypassed the CORS whitelist defined in settings and allowed cross-origin authenticated requests from any domain, presenting a critical security risk.
**Learning:** Hardcoding a catch-all regex for CORS origins neutralizes environment-based configuration protections and negates the security benefits of CORS when credentials are allowed.
**Prevention:** Strictly rely on the `allow_origins` array loaded from safe configuration blocks. Never use catch-all wildcard regexes (e.g., `.*`) with credentialed requests in FastAPI's CORSMiddleware.
