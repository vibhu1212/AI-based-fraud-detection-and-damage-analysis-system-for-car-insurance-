## 2025-03-09 - Resolve Memory Bloat in Eager Loaded Paginated Endpoint
**Learning:** In SQLAlchemy, combining Python-level pagination (array slicing) with eager-loaded collections (`joinedload`, `selectinload`) causes severe memory bloat because all historical records are fetched into memory with heavy ORM objects just to calculate top-level statistics and then most of them are discarded for the paginated list.
**Action:** Always separate the aggregate statistic computation into a lightweight query (fetching only specific columns using `db.query(Model.col1, Model.col2)`) and use explicit SQL pagination (`.offset().limit()`) on the main eager-loaded query to construct the response payload.

## 2024-04-06 - N+1 Queries in Detail Views
**Learning:** In endpoints that aggregate related entities to build extensive views (like `get_surveyor_claim_detail` fetching damages, ICVEs, photos, etc.), retrieving a parent or constant related object (like `Policy`) inside a loop over a child collection (like `damages`) introduces a severe N+1 database bottleneck.
**Action:** When constructing complex response objects that iterate over lists of models, ensure that database lookups for static or common relational data (e.g., the claim's overarching policy details) are moved to a single query *before* the loop.

## 2025-05-01 - Avoid Re-instantiating Expensive Objects in Loops
**Learning:** In endpoints that iterate over lists of models (like processing damage detections), repeatedly computing complex static relational objects (like `VehicleInfo` from a policy) or instantiating factories (`get_cost_estimator()`) inside the loop introduces a massive CPU and memory bottleneck, dropping execution speed by nearly 50x in large arrays.
**Action:** When iterating through child collections (like damages), always ensure that complex constant objects or estimators reliant on parent data are pre-computed or instantiated *before* entering the loop.

## 2025-05-10 - Eager Loading Before `.count()` Overhead
**Learning:** In SQLAlchemy endpoints with pagination, applying eager loads (like `joinedload` or `selectinload`) to a base query *before* calculating the `.count()` introduces unnecessary overhead. The database still parses and applies joins/subqueries internally for the count, wasting CPU/memory for data that isn't actually returned.
**Action:** Always wait to apply `.options(...)` containing eager loads until *after* the `.count()` calculation is performed on the lightweight base query, and just before executing the final paginated `.offset().limit().all()` query.

## 2025-05-15 - Optimize Redundant Iterations in Data Transformation
**Learning:** Using multiple list comprehensions to filter and map a list of objects creates multiple intermediate arrays and processes the same dataset $O(N \times M)$ times. When transformation functions (`to_claim_summary`) are also called in subsequent list comprehensions, the overhead compounds significantly.
**Action:** When grouping or transforming arrays into multiple separate filtered collections, use a single-pass $O(N)$ loop with pre-initialized lists to group and map data simultaneously, preventing intermediate list allocations and redundant iterations.
