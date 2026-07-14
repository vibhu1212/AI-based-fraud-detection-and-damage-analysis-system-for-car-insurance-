## 2024-07-14 - Unused Eager Loading Bloat
**Learning:** Using `selectinload` or `joinedload` for relationships that are never accessed by the response schema causes unnecessary database queries and ORM memory bloat.
**Action:** Always verify if the Pydantic response schema actually requires the eager-loaded relationship before adding it to the SQLAlchemy query.
