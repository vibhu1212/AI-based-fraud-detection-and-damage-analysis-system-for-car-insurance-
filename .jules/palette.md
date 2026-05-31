## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.

## 2026-05-05 - Avoid Duplicate HTML Attributes in JSX
**Learning:** Duplicate HTML attributes like `title` in JSX (React) can cause unpredictable behavior or overwrite each other in a non-deterministic way depending on parser evaluation order. In complex ternary operators, multiple logic branches sometimes lead to duplicated attributes when copy-pasting.
**Action:** Always verify that attributes (especially `title` or `aria-*`) appear only once per JSX element, merging logic into a single ternary or variable when conditions are complex.

## 2026-06-01 - Accessible Tooltips on Disabled Buttons (Reinforced)
**Learning:** Using the native `disabled` attribute blocks pointer events on all elements, eliminating the ability to see tooltips explaining why a button is disabled. It's especially important to apply generic styling (`.btn[aria-disabled="true"]`) rather than targeting specific button variants.
**Action:** Instead of `disabled`, use `aria-disabled="true"`, prevent the action in `onClick`, and apply styles to `.btn[aria-disabled="true"]`.
