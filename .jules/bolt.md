## 2024-06-03 - Prevent N+1 Query on Audit Event Actor Enrichment
**Learning:** Iterating over paginated audit events and accessing the related actor causes an N+1 query bottleneck.
**Action:** Explicitly use eager loading via `.options(joinedload(AuditEvent.actor))` after calculating the total count to avoid unnecessary JOINs during count and prevent N+1 queries during iteration.
