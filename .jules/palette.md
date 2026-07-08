## 2025-03-05 - Screen reader support for dynamic error messages
**Learning:** Dynamically rendered error blocks (e.g., `{error && <div>...</div>}`) in React are not automatically announced by screen readers when they appear.
**Action:** Always add `role="alert"` or `aria-live="assertive"` to these containers to ensure immediate screen reader feedback.
