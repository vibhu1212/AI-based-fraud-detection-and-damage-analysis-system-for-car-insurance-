## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.

## 2026-05-05 - Avoid Duplicate HTML Attributes in JSX
**Learning:** Duplicate HTML attributes like `title` in JSX (React) can cause unpredictable behavior or overwrite each other in a non-deterministic way depending on parser evaluation order. In complex ternary operators, multiple logic branches sometimes lead to duplicated attributes when copy-pasting.
**Action:** Always verify that attributes (especially `title` or `aria-*`) appear only once per JSX element, merging logic into a single ternary or variable when conditions are complex.

## 2025-06-07 - Accessible Tooltips on Disabled Buttons
**Learning:** Using the native HTML `disabled` attribute on buttons blocks pointer events, which prevents tooltips (via the `title` attribute) from displaying, frustrating users trying to understand why a button is disabled.
**Action:** Use `aria-disabled={true}` and manually prevent default actions in the `onClick` handler. Apply disabled visual styling via `[aria-disabled="true"]` in CSS.

## 2026-06-12 - Prevent Image Removal During Processing
**Learning:** During asynchronous module processing (like running an AI pipeline on an image), allowing users to delete the currently processing image can cause silent state desynchronization, index out-of-bounds errors, and broken backend expectations. The native 'remove image' buttons (like '✕') typically lack loading states.
**Action:** Always disable inline actions that modify array indices (e.g., removing images) during active processing by setting `aria-disabled={true}`, calling `e.preventDefault()` in the click handler, and providing an explanatory tooltip like "Cannot remove images while processing".
