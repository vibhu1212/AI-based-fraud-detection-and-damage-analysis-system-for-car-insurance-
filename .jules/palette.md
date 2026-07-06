
## 2026-07-06 - Accessible Tooltips for Disabled Buttons
**Learning:** Native `disabled` attributes block pointer events, preventing tooltips from appearing. This hides important context from users about why an action is unavailable.
**Action:** Use `aria-disabled={condition ? "true" : "false"}`, add a descriptive `title`, and handle event prevention manually in the click handler.
