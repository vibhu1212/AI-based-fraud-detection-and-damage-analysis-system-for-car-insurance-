## 2024-07-08 - N+1 Queries in Audit Logs
**Learning:** In backend/app/api/audit.py, querying audit events and then iterating over them to access `event.actor.name` triggered an N+1 query for each event's actor because the relationship wasn't eagerly loaded.
**Action:** Always use `.options(joinedload(...))` on SQLAlchemy queries when related attributes will be accessed in a loop, specifically for list endpoints.
