## 2024-08-01 - Tooltips for Disabled Buttons
**Learning:** Native `disabled` buttons swallow pointer events and cannot show tooltips, preventing users from understanding *why* an action is blocked. Removing it breaks CSS `:disabled` styles unless specifically handled.
**Action:** Use `aria-disabled="true"`, prevent the action in the `onClick` handler, provide a helpful `title`, and add inline styles mimicking the disabled visual state (e.g., `opacity: 0.5, cursor: 'not-allowed'`) if CSS doesn't handle `.btn[aria-disabled="true"]`.
