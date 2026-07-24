## 2024-07-24 - Hardcoded Roboflow API Key
**Vulnerability:** Hardcoded API key (GRgWSZWrzNDLYeQycYqb) found in backend/scripts/upload_to_roboflow.py.
**Learning:** Command-line argument defaults shouldn't contain sensitive credentials.
**Prevention:** Rely on environment variables (e.g. os.environ.get) for secrets rather than hardcoded defaults.
