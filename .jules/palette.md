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

## 2024-06-27 - Screen Reader Announcements for Dynamic Error Blocks
**Learning:** Dynamically rendered error blocks (e.g., `{error && <div>...</div>}`) are not automatically announced by screen readers, meaning visually impaired users may not realize an error has occurred after taking an action.
**Action:** Always add `role="alert"` or `aria-live="assertive"` to dynamically rendered error containers to ensure immediate screen reader feedback.
