## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Unescaped Jinja2 Templates
**Vulnerability:** The Jinja2 `Environment` in `pdf_generator.py` was initialized without `autoescape=True`, making the application vulnerable to Server-Side Template Injection (SSTI) and Cross-Site Scripting (XSS) when generating PDFs with user-supplied data.
**Learning:** By default, Jinja2 does not escape variables. This means any user input rendered in a template can execute arbitrary HTML or scripts unless `autoescape` is explicitly configured.
**Prevention:** Always initialize Jinja2 `Environment` with `autoescape=select_autoescape(['html', 'xml'])` when rendering templates that might contain user input, especially for PDF generation or web views.
