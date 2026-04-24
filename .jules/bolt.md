## 2025-03-09 - Resolve Memory Bloat in Eager Loaded Paginated Endpoint
**Learning:** In SQLAlchemy, combining Python-level pagination (array slicing) with eager-loaded collections (`joinedload`, `selectinload`) causes severe memory bloat because all historical records are fetched into memory with heavy ORM objects just to calculate top-level statistics and then most of them are discarded for the paginated list.
**Action:** Always separate the aggregate statistic computation into a lightweight query (fetching only specific columns using `db.query(Model.col1, Model.col2)`) and use explicit SQL pagination (`.offset().limit()`) on the main eager-loaded query to construct the response payload.

## 2024-04-06 - N+1 Queries in Detail Views
**Learning:** In endpoints that aggregate related entities to build extensive views (like `get_surveyor_claim_detail` fetching damages, ICVEs, photos, etc.), retrieving a parent or constant related object (like `Policy`) inside a loop over a child collection (like `damages`) introduces a severe N+1 database bottleneck.
**Action:** When constructing complex response objects that iterate over lists of models, ensure that database lookups for static or common relational data (e.g., the claim's overarching policy details) are moved to a single query *before* the loop.

## 2025-03-09 - O(N*M) Dictionary Grouping
**Learning:** When grouping objects into dictionaries based on a known list of keys (like Enum values), nesting a list comprehension inside a loop over the keys forces a full iteration of the data list for every single key, resulting in an O(N * M) time complexity.
**Action:** When optimizing Python code for grouping lists of objects by an attribute, avoid nested list comprehensions (which cause $O(N \times M)$ complexity). Instead, use a single-pass $O(N)$ loop with a pre-initialized dictionary and hash map lookup (e.g., `if item.attr in grouped_dict: grouped_dict[item.attr].append(item)`).
