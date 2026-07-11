## 2026-07-11 - Prevent N+1 queries in Audit Logs
**Learning:** The audit logs endpoint iterated over events and lazily loaded the actor relationship, causing an N+1 query problem.
**Action:** Use `.options(joinedload(Model.relationship))` to eagerly fetch related models when they will be needed in loops.
