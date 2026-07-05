
## 2024-07-05 - Accessible Tooltips for Disabled Buttons
**Learning:** Native `disabled` attributes block pointer events, preventing tooltips from appearing and leaving users confused about why a button is inactive.
**Action:** Use `aria-disabled="true"` with a `title` attribute to preserve pointer events and explain the state, while preventing clicks via `e.preventDefault()` in the handler.
