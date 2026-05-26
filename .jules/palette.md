## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.

## 2026-05-05 - Avoid Duplicate HTML Attributes in JSX
**Learning:** Duplicate HTML attributes like `title` in JSX (React) can cause unpredictable behavior or overwrite each other in a non-deterministic way depending on parser evaluation order. In complex ternary operators, multiple logic branches sometimes lead to duplicated attributes when copy-pasting.
**Action:** Always verify that attributes (especially `title` or `aria-*`) appear only once per JSX element, merging logic into a single ternary or variable when conditions are complex.

## 2024-11-23 - Apply Generic Disabled Styles
**Learning:** When styling disabled buttons in the frontend, apply the styles to the generic `.btn:disabled, .btn[aria-disabled="true"]` selectors to ensure consistent visual feedback across all button variants (e.g., primary, secondary, danger) rather than targeting specific classes.
**Action:** Use generic base classes combined with state selectors for consistent styles.
