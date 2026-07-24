## 2024-07-24 - Faster Image Previews
**Learning:** FileReader.readAsDataURL blocks the main thread with expensive base64 encoding and causes memory bloat. URL.createObjectURL is instantaneous and non-blocking.
**Action:** Always use URL.createObjectURL for frontend image previews instead of FileReader, ensuring proper cleanup on unmount.
