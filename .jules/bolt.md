## 2024-05-24 - N+1 Queries in Audit Logs
**Learning:** When fetching paginated lists of SQLAlchemy ORM objects that will be iterated over to access related attributes (like event.actor.name), not using eager loading causes an N+1 query bottleneck. Eager loading options must be applied *after* computing .count() to avoid unnecessary JOINs and potential count errors.
**Action:** Always use .options(joinedload(Model.relationship)) after the count query when relationships are accessed in loops.

## 2024-05-25 - React Memory Leaks with Object URLs
**Learning:** Using `URL.createObjectURL(file)` is significantly faster than `FileReader.readAsDataURL` for local file previews, but it introduces a memory leak if the generated URLs are not revoked.
**Action:** When implementing `URL.createObjectURL` in React components, always store the generated URL in a `useRef` and ensure it is cleaned up using `URL.revokeObjectURL(ref.current)` both before setting a new URL and inside a `useEffect` cleanup function on component unmount.
