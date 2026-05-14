## 2025-03-09 - Resolve Memory Bloat in Eager Loaded Paginated Endpoint
**Learning:** In SQLAlchemy, combining Python-level pagination (array slicing) with eager-loaded collections (`joinedload`, `selectinload`) causes severe memory bloat because all historical records are fetched into memory with heavy ORM objects just to calculate top-level statistics and then most of them are discarded for the paginated list.
**Action:** Always separate the aggregate statistic computation into a lightweight query (fetching only specific columns using `db.query(Model.col1, Model.col2)`) and use explicit SQL pagination (`.offset().limit()`) on the main eager-loaded query to construct the response payload.

## 2024-04-06 - N+1 Queries in Detail Views
**Learning:** In endpoints that aggregate related entities to build extensive views (like `get_surveyor_claim_detail` fetching damages, ICVEs, photos, etc.), retrieving a parent or constant related object (like `Policy`) inside a loop over a child collection (like `damages`) introduces a severe N+1 database bottleneck.
**Action:** When constructing complex response objects that iterate over lists of models, ensure that database lookups for static or common relational data (e.g., the claim's overarching policy details) are moved to a single query *before* the loop.

## 2025-05-01 - Avoid Re-instantiating Expensive Objects in Loops
**Learning:** In endpoints that iterate over lists of models (like processing damage detections), repeatedly computing complex static relational objects (like `VehicleInfo` from a policy) or instantiating factories (`get_cost_estimator()`) inside the loop introduces a massive CPU and memory bottleneck, dropping execution speed by nearly 50x in large arrays.
**Action:** When iterating through child collections (like damages), always ensure that complex constant objects or estimators reliant on parent data are pre-computed or instantiated *before* entering the loop.

## 2025-10-24 - Avoiding O(N^2) in List Merging and O(N log N) Max Search
**Learning:** Nested loops across related datasets (e.g., matching damages to depth measurements in `backend/app/api/modules.py`) can cause significant O(N^2) CPU overhead when scaling array sizes. Similarly, retrieving the latest item from an unsorted list by sorting and grabbing index 0 (`sorted(items)[0]`) incurs an unnecessary O(N log N) penalty with extra list allocations.
**Action:** Always pre-build hash maps (dictionaries) before looping to correlate array items, achieving O(N) access. When finding a single extreme value in an iterable, strictly use `max(items, key=...)` or `min()` to achieve O(N) single-pass performance.
