## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.

## 2026-05-05 - Avoid Duplicate HTML Attributes in JSX
**Learning:** Duplicate HTML attributes like `title` in JSX (React) can cause unpredictable behavior or overwrite each other in a non-deterministic way depending on parser evaluation order. In complex ternary operators, multiple logic branches sometimes lead to duplicated attributes when copy-pasting.
**Action:** Always verify that attributes (especially `title` or `aria-*`) appear only once per JSX element, merging logic into a single ternary or variable when conditions are complex.

## 2024-05-24 - Consistent Button Disabled Styles
**Learning:** The native `disabled` attribute prevents tooltips, but generic button disabled styles `.btn:disabled, .btn[aria-disabled="true"]` should also be used instead of variant-specific `.btn-primary` styles to ensure consistent styling of disabled buttons across all button variants without adding custom CSS.
**Action:** When updating generic button elements with `aria-disabled` for tooltips, ensure that CSS targeting disabled states is applied to generic class names (like `.btn`) rather than specific variant classes.
