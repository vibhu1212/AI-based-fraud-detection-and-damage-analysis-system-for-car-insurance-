## 2024-07-12 - Screen reader support for dynamic error blocks
**Learning:** In React apps, dynamically rendered error blocks (e.g., `{error && <div>...</div>}`) are not automatically announced by screen readers when they appear in the DOM.
**Action:** Always add `role="alert"` to these dynamic error containers to ensure immediate screen reader feedback without requiring focus change.
