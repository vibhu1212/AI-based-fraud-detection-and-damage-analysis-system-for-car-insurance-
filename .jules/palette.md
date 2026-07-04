## 2026-07-04 - Accessible tooltips on disabled buttons
**Learning:** Native `disabled` attributes block pointer events, preventing tooltips from showing and confusing users as to why an action is unavailable.
**Action:** Use `aria-disabled` alongside a `title` attribute and manually prevent the action in the `onClick` handler to provide accessible explanations for disabled states.
