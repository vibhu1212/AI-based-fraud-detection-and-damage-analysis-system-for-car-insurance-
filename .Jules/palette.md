## 2025-01-20 - Drop zones lacking keyboard accessibility
**Learning:** Found a pattern where interactive `div` elements acting as file drop zones in React components (`ModuleTestPanel.tsx`, `PipelineTestMode.tsx`) had `onClick` handlers but lacked keyboard accessibility. Users navigating via keyboard could not trigger the file dialog.
**Action:** When implementing custom interactive components like drop zones using generic elements (`div`, `span`), always ensure they receive keyboard support by adding `role="button"`, `tabIndex={0}`, an `onKeyDown` handler that responds to 'Enter' and 'Space', and visible focus styles (`:focus-visible`).

## 2025-04-07 - Add inline visual/audio feedback to copy actions
**Learning:** Found an interactive button (`Copy JSON` in `ModuleTestPanel.tsx`) that silently performed an action (`navigator.clipboard.writeText`) without providing user feedback or screen reader updates. This leaves users uncertain if the action succeeded.
**Action:** When implementing copy buttons or similar quick inline actions that do not change page state, provide an inline success state (e.g., swapping "Copy" for "✅ Copied!" for 2 seconds) and include the `aria-live="polite"` attribute so screen readers announce the text change to users seamlessly.

## 2025-05-04 - `disabled` attributes silence screen readers for missing tooltips
**Learning:** Found a pattern in `ModuleTestPanel.tsx`, `PipelineTestMode.tsx`, and `BenchmarkView.tsx` where primary buttons were using the native `disabled` attribute. Native `disabled` buttons drop out of the tab order and cannot receive focus, which means users navigating via keyboard cannot reach the button to trigger a tooltip explaining *why* it is disabled.
**Action:** When a disabled button needs to convey state information (e.g., via a `title` or tooltip about missing input), do not use the native `disabled` attribute. Instead, use `aria-disabled="true"`, prevent default execution via JavaScript in the `onClick` handler, and ensure CSS targets `[aria-disabled="true"]` to visually match the disabled state (e.g., opacity, cursor).
