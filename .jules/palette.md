## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.

## 2026-05-05 - Avoid Duplicate HTML Attributes in JSX
**Learning:** Duplicate HTML attributes like `title` in JSX (React) can cause unpredictable behavior or overwrite each other in a non-deterministic way depending on parser evaluation order. In complex ternary operators, multiple logic branches sometimes lead to duplicated attributes when copy-pasting.
**Action:** Always verify that attributes (especially `title` or `aria-*`) appear only once per JSX element, merging logic into a single ternary or variable when conditions are complex.

## 2025-06-07 - Accessible Tooltips on Disabled Buttons
**Learning:** Using the native HTML `disabled` attribute on buttons blocks pointer events, which prevents tooltips (via the `title` attribute) from displaying, frustrating users trying to understand why a button is disabled.
**Action:** Use `aria-disabled={true}` and manually prevent default actions in the `onClick` handler. Apply disabled visual styling via `[aria-disabled="true"]` in CSS.
## 2026-06-19 - Prevent state desynchronization during async tasks
**Learning:** Disabling inline actions (like removing an image) during async batch operations prevents silent state desynchronization with backend indices. However, using the native `disabled` attribute blocks pointer events, breaking tooltips that explain *why* the button is disabled.
**Action:** Use `aria-disabled={true}` along with an explanatory `title` and manually prevent the action in the click handler (via `e.preventDefault()`).
## 2026-06-23 - Accessible Alert Roles for Dynamic Errors
**Learning:** In React applications, dynamically rendered error blocks (e.g., `{error && <div>...</div>}`) are not automatically announced by screen readers when they appear in the DOM. This causes visually impaired users to miss critical feedback, such as form validation failures or API errors.
**Action:** Always add `role="alert"` (or `aria-live="assertive"`) to the container of dynamically rendered error messages to ensure screen readers immediately interrupt and announce the error to the user.
