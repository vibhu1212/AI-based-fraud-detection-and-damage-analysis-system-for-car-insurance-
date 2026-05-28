## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.

## 2026-05-05 - Avoid Duplicate HTML Attributes in JSX
**Learning:** Duplicate HTML attributes like `title` in JSX (React) can cause unpredictable behavior or overwrite each other in a non-deterministic way depending on parser evaluation order. In complex ternary operators, multiple logic branches sometimes lead to duplicated attributes when copy-pasting.
**Action:** Always verify that attributes (especially `title` or `aria-*`) appear only once per JSX element, merging logic into a single ternary or variable when conditions are complex.

## 2024-05-28 - Generic Disabled Button States
**Learning:** Applying disabled state styles (`opacity: 0.5`, `cursor: not-allowed`) to specific button variants like `.btn-primary:disabled` causes inconsistent visual feedback when other variants (e.g. `.btn-danger`) are disabled but don't look disabled.
**Action:** Apply disabled styles to the generic base class (e.g. `.btn:disabled, .btn[aria-disabled="true"]`) so all button variants inherit the correct disabled appearance.
