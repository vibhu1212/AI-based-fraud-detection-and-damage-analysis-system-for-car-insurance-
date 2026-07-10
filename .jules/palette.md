## 2024-07-10 - Accessible Error Blocks
**Learning:** Dynamically rendered error blocks in React (e.g., `{error && <div>...</div>}`) are not automatically announced by screen readers.
**Action:** Always add `role="alert"` or `aria-live="assertive"` to these containers to ensure immediate screen reader feedback.
