## 2024-03-24 - Accessible tooltips on disabled buttons
**Learning:** Native `disabled` attributes on buttons block pointer events, preventing tooltips from displaying on hover, which hides why a button is disabled from users.
**Action:** Use `aria-disabled={condition ? "true" : "false"}` combined with a `title` attribute, and manually prevent the action in `onClick` using `e.preventDefault()` to maintain accessibility and functionality.
