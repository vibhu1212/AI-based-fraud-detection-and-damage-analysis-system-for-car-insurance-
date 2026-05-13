## 2024-05-13 - JSX Strict Mode Enforcement
**Learning:** React/JSX strict mode natively prevents duplicate attributes on elements (like `title`). If added, this fails the Vite + TypeScript build with error TS17001. Using conditional attributes requires carefully structuring a single attribute based on state.
**Action:** Always verify components don't have overlapping static and dynamic attributes when refactoring for accessibility (e.g. adding dynamic `title` or `aria-*`).
