## 2024-05-24 - Tooltips on disabled buttons require specific CSS handling
**Learning:** When refactoring native `disabled` attributes to `aria-disabled` for tooltip accessibility, the visual disabled styling (opacity, cursor change) may be lost if the global CSS does not properly select `[aria-disabled="true"]`. If the button looks active but doesn't work, it causes user frustration.
**Action:** Always verify that `.btn[aria-disabled="true"]` is correctly styled in the global CSS (`index.css`) to match the `.btn:disabled` styles. In this repo, `index.css` already correctly targets it.
