## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.

## 2026-05-05 - Avoid Duplicate HTML Attributes in JSX
**Learning:** Duplicate HTML attributes like `title` in JSX (React) can cause unpredictable behavior or overwrite each other in a non-deterministic way depending on parser evaluation order. In complex ternary operators, multiple logic branches sometimes lead to duplicated attributes when copy-pasting.
**Action:** Always verify that attributes (especially `title` or `aria-*`) appear only once per JSX element, merging logic into a single ternary or variable when conditions are complex.

## 2024-06-02 - Accessible Tooltips on Disabled Buttons
**Learning:** The native HTML `disabled` attribute blocks pointer events, preventing tooltips from appearing and leaving users without context on why an action is blocked.
**Action:** Use `aria-disabled={true}` with a `title` explaining the reason, manually prevent the action in the `onClick` handler, and apply disabled styles to the generic `.btn:disabled, .btn[aria-disabled="true"]` selectors.
