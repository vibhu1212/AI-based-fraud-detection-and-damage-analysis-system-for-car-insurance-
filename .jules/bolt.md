## 2024-05-24 - N+1 Queries in Audit Logs
**Learning:** When fetching paginated lists of SQLAlchemy ORM objects that will be iterated over to access related attributes (like event.actor.name), not using eager loading causes an N+1 query bottleneck. Eager loading options must be applied *after* computing .count() to avoid unnecessary JOINs and potential count errors.
**Action:** Always use .options(joinedload(Model.relationship)) after the count query when relationships are accessed in loops.
## 2024-05-24 - FileReader Base64 Encoding Memory Bloat
**Learning:** Using `FileReader.readAsDataURL` to generate image previews in React components causes severe main-thread blocking and memory bloat because it synchronously performs a full base64 encoding of the file content in the JS heap. `URL.createObjectURL(file)` generates an instantaneous, lightweight object reference that doesn't block the thread.
**Action:** Always use `URL.createObjectURL` for fast local image previews instead of `FileReader`, but ensure you track the generated URL (e.g. using `useRef`) and clean it up using `URL.revokeObjectURL` on component unmount or when selecting a new file to prevent memory leaks.
