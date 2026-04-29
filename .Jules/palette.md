## 2025-01-20 - Drop zones lacking keyboard accessibility
**Learning:** Found a pattern where interactive `div` elements acting as file drop zones in React components (`ModuleTestPanel.tsx`, `PipelineTestMode.tsx`) had `onClick` handlers but lacked keyboard accessibility. Users navigating via keyboard could not trigger the file dialog.
**Action:** When implementing custom interactive components like drop zones using generic elements (`div`, `span`), always ensure they receive keyboard support by adding `role="button"`, `tabIndex={0}`, an `onKeyDown` handler that responds to 'Enter' and 'Space', and visible focus styles (`:focus-visible`).

## 2025-04-07 - Add inline visual/audio feedback to copy actions
**Learning:** Found an interactive button (`Copy JSON` in `ModuleTestPanel.tsx`) that silently performed an action (`navigator.clipboard.writeText`) without providing user feedback or screen reader updates. This leaves users uncertain if the action succeeded.
**Action:** When implementing copy buttons or similar quick inline actions that do not change page state, provide an inline success state (e.g., swapping "Copy" for "✅ Copied!" for 2 seconds) and include the `aria-live="polite"` attribute so screen readers announce the text change to users seamlessly.

## 2025-05-15 - Tooltips on disabled buttons
**Learning:** Adding a `title` attribute to a button with the standard `disabled` attribute fails to provide accessible feedback (or any tooltip in many browsers) because disabled elements don't capture pointer events or receive keyboard focus. Users are left wondering why a button cannot be clicked.
**Action:** When implementing tooltips on disabled-looking elements, use `aria-disabled="true"` instead of `disabled`, manually intercept clicks in JavaScript (e.g. returning early), and apply disabled styling using CSS selectors like `[aria-disabled="true"]`. This maintains the visually disabled appearance while preserving focusability and enabling tooltips.
