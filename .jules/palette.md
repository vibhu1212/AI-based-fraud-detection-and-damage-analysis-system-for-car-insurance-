## 2024-06-29 - Native Disabled Attributes Break Tooltips
**Learning:** Using the native HTML `disabled` attribute on buttons blocks pointer events in many browsers, preventing tooltips (`title` attribute) from appearing and breaking focus for screen readers.
**Action:** For complex UI states where users need to know *why* a button is disabled, replace the native `disabled` attribute with `aria-disabled={true}`, add a descriptive `title`, and handle the disabled state programmatically in the `onClick` handler with `e.preventDefault()`.
