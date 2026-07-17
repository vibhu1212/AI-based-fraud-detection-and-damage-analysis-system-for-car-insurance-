## 2024-07-17 - Accessible Disabled Buttons & Alert Roles
**Learning:** Native disabled attributes prevent pointer events, breaking tooltips, and dynamic error blocks are missed by screen readers without role="alert".
**Action:** Replaced disabled with aria-disabled="true" and a title, and added role="alert" to error blocks.
