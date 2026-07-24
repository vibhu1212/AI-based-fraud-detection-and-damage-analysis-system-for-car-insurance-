## 2025-03-05 - Accessible Dynamic Error Messages
**Learning:** Dynamically rendered error blocks (e.g., `{error && <div>...</div>}`) are not automatically announced by screen readers, meaning visually impaired users may miss critical failure states.
**Action:** Always add `role="alert"` to dynamically rendered error containers to ensure immediate screen reader feedback.
