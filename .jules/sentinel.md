## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Jinja2 Template Injection Vulnerability
**Vulnerability:** The Jinja2 `Environment` was initialized without `autoescape=select_autoescape(['html', 'xml'])`, leading to potential Server-Side Template Injection (SSTI) and Cross-Site Scripting (XSS) vulnerabilities during PDF report generation via Weasyprint.
**Learning:** Jinja2 `Environment` defaults to `autoescape=False`. If user data is rendered into an HTML template without escaping, it can execute arbitrary scripts or inject malicious content.
**Prevention:** Always explicitly set `autoescape=select_autoescape(['html', 'xml'])` when initializing a Jinja2 `Environment` to ensure dynamic HTML rendering is safe from injection attacks.
