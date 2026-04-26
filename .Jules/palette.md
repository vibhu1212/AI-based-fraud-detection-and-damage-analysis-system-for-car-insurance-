## 2025-01-20 - Drop zones lacking keyboard accessibility
**Learning:** Found a pattern where interactive `div` elements acting as file drop zones in React components (`ModuleTestPanel.tsx`, `PipelineTestMode.tsx`) had `onClick` handlers but lacked keyboard accessibility. Users navigating via keyboard could not trigger the file dialog.
**Action:** When implementing custom interactive components like drop zones using generic elements (`div`, `span`), always ensure they receive keyboard support by adding `role="button"`, `tabIndex={0}`, an `onKeyDown` handler that responds to 'Enter' and 'Space', and visible focus styles (`:focus-visible`).

## 2025-04-07 - Add inline visual/audio feedback to copy actions
**Learning:** Found an interactive button (`Copy JSON` in `ModuleTestPanel.tsx`) that silently performed an action (`navigator.clipboard.writeText`) without providing user feedback or screen reader updates. This leaves users uncertain if the action succeeded.
**Action:** When implementing copy buttons or similar quick inline actions that do not change page state, provide an inline success state (e.g., swapping "Copy" for "✅ Copied!" for 2 seconds) and include the `aria-live="polite"` attribute so screen readers announce the text change to users seamlessly.

## 2025-04-26 - Disabled buttons lacking tooltips for context
**Learning:** Found a pattern where disabled primary buttons (like 'Run Pipeline' or 'Run Benchmark') used the native `disabled` attribute, making them inaccessible to hover/focus tooltips in some browsers, leaving users without context on why an action is unavailable.
**Action:** When a disabled button requires explanatory context (like a tooltip), avoid the native `disabled` attribute. Instead, use `aria-disabled="true"`, conditionally remove the `onClick` handler, provide a helpful `title` attribute, and ensure CSS targets `[aria-disabled="true"]` for visual styling.
