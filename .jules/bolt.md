## 2025-03-09 - Resolve Memory Bloat in Eager Loaded Paginated Endpoint
**Learning:** In SQLAlchemy, combining Python-level pagination (array slicing) with eager-loaded collections (`joinedload`, `selectinload`) causes severe memory bloat because all historical records are fetched into memory with heavy ORM objects just to calculate top-level statistics and then most of them are discarded for the paginated list.
**Action:** Always separate the aggregate statistic computation into a lightweight query (fetching only specific columns using `db.query(Model.col1, Model.col2)`) and use explicit SQL pagination (`.offset().limit()`) on the main eager-loaded query to construct the response payload.

## 2024-04-06 - N+1 Queries in Detail Views
**Learning:** In endpoints that aggregate related entities to build extensive views (like `get_surveyor_claim_detail` fetching damages, ICVEs, photos, etc.), retrieving a parent or constant related object (like `Policy`) inside a loop over a child collection (like `damages`) introduces a severe N+1 database bottleneck.
**Action:** When constructing complex response objects that iterate over lists of models, ensure that database lookups for static or common relational data (e.g., the claim's overarching policy details) are moved to a single query *before* the loop.

## 2024-04-29 - O(N) Dictionary Grouping and Safe Key Initialization
**Learning:** When grouping objects by an enum attribute, replacing nested list comprehensions (which take O(N * M) time) with a single-pass O(N) loop dramatically improves performance. However, hardcoding dictionary initialization to the enum (`{status.value: [] for status in ClaimStatus}`) can inadvertently introduce extra keys that were not present in the original output, potentially breaking frontend consumers that expect a strict schema.
**Action:** When refactoring O(N * M) dictionary groupings to O(N) single-pass loops, always initialize the empty dictionary safely based on the original data structure's dynamic keys (e.g., `grouped_dict = {k: [] for k in original_keys}`) to preserve the exact API contract while gaining the speedup.
