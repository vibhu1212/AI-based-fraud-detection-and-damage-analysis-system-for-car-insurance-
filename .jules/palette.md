## 2026-07-18 - Tooltips on Disabled Buttons
**Learning:** Native disabled attributes block pointer events, preventing tooltips on disabled buttons.
**Action:** Use aria-disabled with explicit string values ('true'/'false'), manually block actions via e.preventDefault(), and provide contextual tooltips.
