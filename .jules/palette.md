
## 2026-07-19 - Accessible Tooltips for Blocked Actions
**Learning:** Native `disabled` attributes swallow pointer events, preventing helpful tooltips from displaying to explain why an action is blocked. Users are left confused.
**Action:** Use `aria-disabled={'true'}` alongside a `title` tooltip, and manually intercept clicks in `onClick` (e.g., `e.preventDefault()`). Ensure CSS handles visual disabled styling via `.btn[aria-disabled="true"]`, as configured in this app's stylesheet.
