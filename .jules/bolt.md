## 2024-05-24 - N+1 Queries in Audit Logs
**Learning:** When fetching paginated lists of SQLAlchemy ORM objects that will be iterated over to access related attributes (like event.actor.name), not using eager loading causes an N+1 query bottleneck. Eager loading options must be applied *after* computing .count() to avoid unnecessary JOINs and potential count errors.
**Action:** Always use .options(joinedload(Model.relationship)) after the count query when relationships are accessed in loops.

## 2026-08-04 - Use URL.createObjectURL for Image Previews
**Learning:** FileReader blocks the main thread with expensive base64 encoding and causes memory bloat. URL.createObjectURL is instantaneous and non-blocking.
**Action:** Use URL.createObjectURL(file) instead of FileReader.readAsDataURL(file) for frontend image previews.
