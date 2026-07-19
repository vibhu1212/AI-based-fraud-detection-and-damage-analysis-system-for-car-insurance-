## 2026-07-19 - Replaced FileReader with URL.createObjectURL
**Learning:** Using FileReader to read large images to base64 blocks the main thread and can cause UI jitter on slow devices.
**Action:** Use URL.createObjectURL instead for faster image previews.
