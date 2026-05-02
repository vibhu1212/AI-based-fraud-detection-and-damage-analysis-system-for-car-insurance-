## 2025-01-20 - Drop zones lacking keyboard accessibility
**Learning:** Found a pattern where interactive `div` elements acting as file drop zones in React components (`ModuleTestPanel.tsx`, `PipelineTestMode.tsx`) had `onClick` handlers but lacked keyboard accessibility. Users navigating via keyboard could not trigger the file dialog.
**Action:** When implementing custom interactive components like drop zones using generic elements (`div`, `span`), always ensure they receive keyboard support by adding `role="button"`, `tabIndex={0}`, an `onKeyDown` handler that responds to 'Enter' and 'Space', and visible focus styles (`:focus-visible`).

## 2025-04-07 - Add inline visual/audio feedback to copy actions
**Learning:** Found an interactive button (`Copy JSON` in `ModuleTestPanel.tsx`) that silently performed an action (`navigator.clipboard.writeText`) without providing user feedback or screen reader updates. This leaves users uncertain if the action succeeded.
**Action:** When implementing copy buttons or similar quick inline actions that do not change page state, provide an inline success state (e.g., swapping "Copy" for "✅ Copied!" for 2 seconds) and include the `aria-live="polite"` attribute so screen readers announce the text change to users seamlessly.

## 2025-05-02 - Disabled elements failing to provide accessible feedback via tooltips
**Learning:** Found a pattern where disabled buttons (`disabled={true}`) had no explanations for their disabled state, leaving users confused about why they couldn't proceed. Because natively disabled HTML elements do not capture pointer events or receive keyboard focus in most browsers, adding a `title` attribute to a `disabled` button fails to show a tooltip.
**Action:** When a button needs to show a tooltip while disabled, do not use the native `disabled` attribute. Instead, use `aria-disabled="true"`, provide a descriptive `title` attribute, handle preventing clicks manually in the `onClick` handler via early returns, and use CSS (e.g., `[aria-disabled="true"]`) to style the button to maintain its visually disabled appearance.
