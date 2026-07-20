## 2024-07-20 - Non-blocking Image Previews
**Learning:** Using FileReader.readAsDataURL for image previews blocks the main thread with expensive base64 encoding and causes memory bloat. URL.createObjectURL is instantaneous and non-blocking.
**Action:** Replaced FileReader with URL.createObjectURL and correctly managed URL revocation across multiple components.
