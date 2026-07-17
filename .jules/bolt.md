## 2024-07-17 - Prevent Unused Eager Loads and N+1 Queries
**Learning:** When using Pydantic serialization with from_attributes=True, nested models (like customer and policy) will trigger N+1 queries if they are not eager loaded. Furthermore, eager loading relationships (like icve_estimates) that are NOT present in the Pydantic schema is a complete waste of memory and DB resources.
**Action:** Always verify if the Pydantic response schema actually requires the eager-loaded relationship before adding it. Remove unused selectinloads and add joinedloads for nested response fields.
