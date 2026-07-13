## 2024-05-24 - Accessible Tooltips for Disabled States
**Learning:** Using native HTML `disabled` attributes blocks pointer events, making it impossible to show helpful tooltips explaining why an action is unavailable.
**Action:** Instead of `disabled`, use `aria-disabled={"true" | "false"}` paired with a `title` attribute and explicitly block the action in the `onClick` handler using `e.preventDefault()`.
