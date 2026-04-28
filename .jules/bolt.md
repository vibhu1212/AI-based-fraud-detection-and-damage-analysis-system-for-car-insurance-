## 2025-03-09 - Resolve Memory Bloat in Eager Loaded Paginated Endpoint
**Learning:** In SQLAlchemy, combining Python-level pagination (array slicing) with eager-loaded collections (`joinedload`, `selectinload`) causes severe memory bloat because all historical records are fetched into memory with heavy ORM objects just to calculate top-level statistics and then most of them are discarded for the paginated list.
**Action:** Always separate the aggregate statistic computation into a lightweight query (fetching only specific columns using `db.query(Model.col1, Model.col2)`) and use explicit SQL pagination (`.offset().limit()`) on the main eager-loaded query to construct the response payload.

## 2024-04-06 - N+1 Queries in Detail Views
**Learning:** In endpoints that aggregate related entities to build extensive views (like `get_surveyor_claim_detail` fetching damages, ICVEs, photos, etc.), retrieving a parent or constant related object (like `Policy`) inside a loop over a child collection (like `damages`) introduces a severe N+1 database bottleneck.
**Action:** When constructing complex response objects that iterate over lists of models, ensure that database lookups for static or common relational data (e.g., the claim's overarching policy details) are moved to a single query *before* the loop.

## 2025-05-15 - Unnecessary O(N*M) loop inside API endpoint resulting in NameError
**Learning:** In the `get_surveyor_overview` endpoint, an $O(N \times M)$ nested iteration loop existed for grouping `processed_claims` by status keys, and it crashed with a `NameError` due to a non-existent `claims_by_status` variable. When creating complex aggregations for API responses, nested loops scaling with enumeration types and dataset size can be significant bottlenecks.
**Action:** Use a single-pass $O(N)$ iteration with a dynamically generated target dictionary initialized through the Enum values directly (e.g., `{status.value: [] for status in ClaimStatus}`). This both guarantees constant lookup time and prevents runtime crashes resulting from hardcoded variable references.
