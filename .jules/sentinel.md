## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Missing Jinja2 Autoescape in PDF Generation
**Vulnerability:** The Jinja2 `Environment` in `PDFGeneratorService` was instantiated without `autoescape=True`, making the application vulnerable to Server-Side Template Injection (SSTI) and Cross-Site Scripting (XSS) when rendering user-provided claim data into PDFs.
**Learning:** Jinja2 defaults `autoescape` to `False` unless explicitly enabled. Any user input rendered into a template without autoescape can execute malicious scripts or template tags.
**Prevention:** Always explicitly set `autoescape=select_autoescape(['html', 'xml'])` when configuring Jinja2 `Environment` instances, particularly when generating HTML for PDFs via Weasyprint.
