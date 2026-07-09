## 2026-07-09 - Prevent N+1 Query in Audit Trail
**Learning:** Accessing relationships (like `event.actor`) while iterating through ORM lists without eager loading causes severe N+1 query bottlenecks.
**Action:** Always use eager loading (e.g., `.options(joinedload(AuditEvent.actor))`) when fetching lists of SQLAlchemy ORM objects that will be iterated over to access related attributes, applying the eager load after computing `count()` when paginating to avoid unnecessary JOINs.
