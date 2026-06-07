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

## 2024-06-07 - N+1 Query in Surveyor Assignment
**Learning:** Calling a database count query inside a loop to determine workloads causes severe N+1 query bottlenecks.
**Action:** Always batch fetch workload counts using a single GROUP BY query and route single-item methods to the batch method to preserve compatibility.

## 2025-05-18 - Eager Loading Before SQLAlchemy Count Causes Overhead
**Learning:** In SQLAlchemy, applying eager load options (`joinedload`, `selectinload`, `contains_eager`) to a query before calling `.count()` forces unnecessary JOINs or subqueries, severely hurting performance.
**Action:** Always calculate `.count()` on a clean base query before chaining `.options()` for eager loading to avoid unnecessary relational processing.

## 2025-05-15 - Correlating Arrays by ID via Nested Loops
**Learning:** In the module testing API (`backend/app/api/modules.py`), correlating arrays of detections (like `damages`) with associated metadata arrays (like `per_damage_depths` from M5) using nested loops to match `damage_index` introduces an O(N*M) complexity bottleneck, which severely impacts performance when processing images with many detected damages.
**Action:** Always pre-build a dictionary (hash map) keyed by the matching identifier (e.g., `damage_index`) outside the primary loop to enable O(1) lookups, reducing overall complexity to O(N + M).
