## 2026-05-06 - Fixing build and lint errors
**Learning:** Found multiple JSX elements with duplicate 'title' attributes in frontend components, which violates strict JSX and React accessibility practices. Found missing state variable in components causing build to fail.
**Action:** When adding attributes like 'title' to components, especially when adding conditionally, make sure to not duplicate the same attribute elsewhere in the JSX tag. Also, make sure all variables/state used are defined.
