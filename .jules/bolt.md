## 2025-03-09 - Resolve Memory Bloat in Eager Loaded Paginated Endpoint
**Learning:** In SQLAlchemy, combining Python-level pagination (array slicing) with eager-loaded collections (`joinedload`, `selectinload`) causes severe memory bloat because all historical records are fetched into memory with heavy ORM objects just to calculate top-level statistics and then most of them are discarded for the paginated list.
**Action:** Always separate the aggregate statistic computation into a lightweight query (fetching only specific columns using `db.query(Model.col1, Model.col2)`) and use explicit SQL pagination (`.offset().limit()`) on the main eager-loaded query to construct the response payload.

## 2024-04-06 - N+1 Queries in Detail Views
**Learning:** In endpoints that aggregate related entities to build extensive views (like `get_surveyor_claim_detail` fetching damages, ICVEs, photos, etc.), retrieving a parent or constant related object (like `Policy`) inside a loop over a child collection (like `damages`) introduces a severe N+1 database bottleneck.
**Action:** When constructing complex response objects that iterate over lists of models, ensure that database lookups for static or common relational data (e.g., the claim's overarching policy details) are moved to a single query *before* the loop.

## 2025-04-26 - O(N) Claims Grouping Optimization
**Learning:** When grouping a list of ORM objects by an attribute (like status enum) in API endpoints, using a nested list comprehension or loop (e.g., iterating through all statuses and then through all claims for each status) creates an O(N x M) operation. This scales poorly as the number of claims or status categories grows, and it can also mask regressions if dictionary keys (statuses) are hardcoded or incorrectly sourced.
**Action:** Always prefer a single-pass O(N) loop with a pre-initialized dictionary and hash map lookup (e.g., dynamically initialized from Enum types: `grouped = {status.value: [] for status in Enum}`) to maintain performance and type-safety.
