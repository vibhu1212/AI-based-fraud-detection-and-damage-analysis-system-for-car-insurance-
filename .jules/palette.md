## 2024-07-16 - Accessible Error Announcements
**Learning:** Dynamically rendered error blocks in React (e.g., `{error && <div>...</div>}`) are not automatically announced by screen readers.
**Action:** Always add `role="alert"` or `aria-live="assertive"` to error containers to ensure immediate screen reader feedback.
