## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.
## 2026-05-23 - Visual Feedback for Copy Buttons
**Learning:** In multiple places across the dashboard, "Copy JSON" buttons correctly perform the clipboard action but lack the state implementation to show temporary visual success feedback (e.g., changing text to "✅ Copied!"). While the ternary logic exists in the JSX, the corresponding state variable is missing.
**Action:** Always verify that actionable buttons have both the visual feedback implemented in the UI and the backing state logic (e.g., `useState` and `setTimeout` reset) properly connected.
