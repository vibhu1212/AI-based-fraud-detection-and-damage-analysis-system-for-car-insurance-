## 2026-04-24 - Accessible Tooltips on Disabled Buttons
**Learning:** Native `disabled` attributes prevent elements from capturing pointer events and receiving keyboard focus in most browsers, which prevents standard CSS hover states and tooltips from working correctly.
**Action:** For actionable elements that need to explain their disabled state, use `aria-disabled="true"` alongside a `title` attribute, manage pointer events/clicks manually in JS, and use CSS selectors like `[aria-disabled="true"]` to style the disabled appearance.
## 2026-04-24 - Duplicate Title Attributes
**Learning:** React/JSX strictness enforces that elements cannot have multiple attributes with the same name (e.g., duplicate `title` attributes). Attempting to do so causes a compilation error (TS17001), though previous code iterations bypassed this somehow.
**Action:** Always verify elements only declare attributes once when refactoring or cleaning up code.
## 2026-04-24 - Unused React State Leads to Build Failures
**Learning:** In strict ESLint and TypeScript environments, declaring a state variable (e.g., `const [copied, setCopied] = useState(false)`) but not importing or fully utilizing it (like omitting the declaration entirely) will cause `pnpm lint` and `pnpm build` to fail.
**Action:** When adding new state or copying patterns, ensure all variables are cleanly declared, fully utilized, and any abandoned state variables are entirely removed to pass strict CI checks.
