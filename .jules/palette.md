## 2024-07-07 - Screen Reader Accessibility for Dynamic Errors
**Learning:** Dynamically rendered error blocks (e.g., `{error && <div>...</div>}`) are not automatically announced by screen readers.
**Action:** Always add `role="alert"` or `aria-live="assertive"` to these error containers to ensure immediate screen reader feedback.
