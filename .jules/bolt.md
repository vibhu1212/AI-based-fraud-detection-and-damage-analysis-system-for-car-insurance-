## 2024-05-24 - Eager Loading Pagination Safely
**Learning:** When fetching paginated lists of SQLAlchemy ORM objects that will be iterated over to access related attributes (causing N+1 queries), eager loading options like `joinedload` can sometimes cause unnecessary JOINs that drastically slow down `.count()` operations if applied too early.
**Action:** Always explicitly apply eager loading options like `.options(joinedload(Model.relationship))` *after* computing `.count()` to avoid unnecessary JOINs and potential count errors.
