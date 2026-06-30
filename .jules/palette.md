## 2024-06-30 - Accessible Tooltips for Disabled Buttons
**Learning:** To implement accessible tooltips on disabled buttons in React components, avoid using the native HTML `disabled` attribute (which blocks pointer events and stops tooltips). Instead, use `aria-disabled={true}` alongside a `title` attribute, and manually prevent the action in the `onClick` handler.
**Action:** Always use `aria-disabled` combined with `title` for disabled interactive elements that need to explain why they are disabled.
