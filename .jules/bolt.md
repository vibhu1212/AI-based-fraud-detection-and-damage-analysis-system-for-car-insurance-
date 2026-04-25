## 2025-03-09 - Resolve Memory Bloat in Eager Loaded Paginated Endpoint
**Learning:** In SQLAlchemy, combining Python-level pagination (array slicing) with eager-loaded collections (`joinedload`, `selectinload`) causes severe memory bloat because all historical records are fetched into memory with heavy ORM objects just to calculate top-level statistics and then most of them are discarded for the paginated list.
**Action:** Always separate the aggregate statistic computation into a lightweight query (fetching only specific columns using `db.query(Model.col1, Model.col2)`) and use explicit SQL pagination (`.offset().limit()`) on the main eager-loaded query to construct the response payload.

## 2024-04-06 - N+1 Queries in Detail Views
**Learning:** In endpoints that aggregate related entities to build extensive views (like `get_surveyor_claim_detail` fetching damages, ICVEs, photos, etc.), retrieving a parent or constant related object (like `Policy`) inside a loop over a child collection (like `damages`) introduces a severe N+1 database bottleneck.
**Action:** When constructing complex response objects that iterate over lists of models, ensure that database lookups for static or common relational data (e.g., the claim's overarching policy details) are moved to a single query *before* the loop.

## 2026-04-25 - Avoid O(N*K) lookups when grouping SQLAlchemy results in Python
**Learning:** Initializing grouping dictionaries dynamically with Enum values (e.g. `grouped_claims = {status.value: [] for status in ClaimStatus}`) avoids both hardcoded string regressions and implicit `NameError` exceptions, enabling efficient $O(N)$ single-pass loops over mapped datasets instead of inefficient nested list comprehensions that scale $O(N \times K)$.
**Action:** When grouping collections based on status/enums in API endpoints, initialize the dictionary proactively via the enum and then iterate over the data in a single pass $O(N)$ using hash map lookups.
