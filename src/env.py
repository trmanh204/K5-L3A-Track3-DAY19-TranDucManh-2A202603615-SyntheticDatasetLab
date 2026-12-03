"""MiniShop SQL Sandbox Environment.

Provides a deterministic, verifiable SQL environment with four standard components:
- reset(seed): builds a deterministic public SQLite DB, an independent hidden snapshot
  SQLite DB with the same schema, a task prompt, and a verified reference SQL solution.
- actions: single read-only SQLite SELECT query wrapped in a ```sql ... ``` block.
- step(action): parses and executes the SQL in a sandboxed read-only SQLite connection
  with an instruction budget (anti-DoS) against both public and hidden snapshots.
- verify(state): delegates to verifier (v1 or v2) returning PASS/FAIL with reason code.
"""

from __future__ import annotations

import hashlib
import random
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_SQL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('bronze', 'silver', 'gold')),
    signup_year INTEGER NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('electronics', 'apparel', 'home', 'books', 'sports')),
    unit_price INTEGER NOT NULL,
    stock_qty INTEGER NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('completed', 'cancelled', 'pending', 'refunded')),
    discount_pct INTEGER NOT NULL
);

CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price INTEGER NOT NULL
);
"""

SCHEMA_DOC = """Tables:
1. customers(customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT, tier TEXT, signup_year INTEGER)
   - tier values: 'bronze', 'silver', 'gold'
2. products(product_id INTEGER PRIMARY KEY, name TEXT, category TEXT, unit_price INTEGER, stock_qty INTEGER)
   - category values: 'electronics', 'apparel', 'home', 'books', 'sports'
3. orders(order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, status TEXT, discount_pct INTEGER)
   - order_date format: 'YYYY-MM-DD'
   - status values: 'completed', 'cancelled', 'pending', 'refunded'
   - discount_pct: integer percentage 0..20 (e.g. 10 means 10% off)
4. order_items(item_id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price INTEGER)
   - Line net revenue formula: quantity * order_items.unit_price * (100 - orders.discount_pct) / 100.0
   - Always use order_items.unit_price (price at purchase time) when computing order revenue/spending.
"""

CITIES_POOL = ["Hanoi", "HoChiMinh", "DaNang", "HaiPhong", "CanTho"]
TIERS = ["bronze", "silver", "gold"]
CATEGORIES = ["electronics", "apparel", "home", "books", "sports"]
STATUSES = ["completed", "cancelled", "pending", "refunded"]
DISCOUNTS = [0, 0, 5, 10, 15, 20]

FIRST_NAMES = [
    "An", "Binh", "Chi", "Dung", "Em", "Giang", "Ha", "Hung",
    "Khanh", "Lan", "Linh", "Long", "Mai", "Minh", "Nam", "Nga",
    "Phuc", "Quang", "Son", "Thao", "Trang", "Tuan", "Vy", "Yen",
]
LAST_NAMES = [
    "Nguyen", "Tran", "Le", "Pham", "Hoang", "Huynh", "Phan", "Vu", "Dang", "Bui",
]

PRODUCT_CATALOG: Dict[str, List[Tuple[str, int, int]]] = {
    "electronics": [
        ("USB-C Hub", 350, 900),
        ("Wireless Mouse", 250, 750),
        ("Mechanical Keyboard", 900, 2200),
        ("Bluetooth Speaker", 600, 1800),
        ("Webcam HD", 500, 1400),
        ("Power Bank", 400, 1100),
    ],
    "apparel": [
        ("Cotton Tee", 150, 400),
        ("Denim Jacket", 650, 1500),
        ("Running Shoes", 800, 2000),
        ("Canvas Backpack", 350, 950),
        ("Wool Hoodie", 500, 1200),
        ("Baseball Cap", 120, 350),
    ],
    "home": [
        ("Desk Lamp", 300, 850),
        ("Ceramic Mug Set", 180, 480),
        ("Coffee Grinder", 550, 1400),
        ("Storage Box", 150, 450),
        ("Air Humidifier", 600, 1600),
        ("Bath Towel Set", 220, 600),
    ],
    "books": [
        ("SQL Patterns", 160, 420),
        ("Python Handbook", 200, 520),
        ("System Design", 260, 650),
        ("Data Pipelines", 220, 580),
        ("Clean Code", 210, 540),
        ("Algorithms Guide", 250, 620),
    ],
    "sports": [
        ("Yoga Mat", 220, 600),
        ("Dumbbell Pair", 450, 1300),
        ("Jump Rope", 100, 300),
        ("Water Bottle", 140, 380),
        ("Resistance Bands", 180, 500),
        ("Badminton Racket", 500, 1450),
    ],
}

TEMPLATE_IDS = [
    "T01_category_revenue_top",
    "T02_city_high_spenders",
    "T03_never_sold_completed",
    "T04_above_category_avg_price",
    "T05_multi_category_customers",
    "T06_city_cancel_rate",
    "T07_tier_avg_order_value",
    "T08_monthly_revenue_above_avg",
    "T09_low_stock_hot_products",
    "T10_top_customer_per_tier",
]


@dataclass
class TaskSpec:
    seed: int
    template_id: str
    difficulty: str
    question: str
    expected_columns: List[str]
    ordered: bool
    reference_sql: str
    public_data: Dict[str, List[Tuple[Any, ...]]]
    hidden_data: Dict[str, List[Tuple[Any, ...]]]
    params: Dict[str, Any] = field(default_factory=dict)

    def build_prompt(self) -> str:
        """Build a self-contained prompt with schema, sample rows, and exact output spec."""
        sample_lines: List[str] = []
        for table in ("customers", "products", "orders", "order_items"):
            rows = self.public_data[table][:3]
            sample_lines.append(f"- {table} (total {len(self.public_data[table])} rows), sample: {rows}")
        samples_text = "\n".join(sample_lines)
        cols_str = ", ".join(self.expected_columns)
        return (
            "You are a SQLite expert. Write a single read-only SQLite SELECT query to answer the task below.\n\n"
            f"{SCHEMA_DOC}\n"
            f"Sample rows from the database (values will vary on evaluation snapshots):\n{samples_text}\n\n"
            f"Task: {self.question}\n"
            f"Required output columns (in this exact order): ({cols_str})\n\n"
            "Rules:\n"
            "- Output ONLY valid SQLite syntax (no PostgreSQL/MySQL-only functions).\n"
            "- Do NOT modify any tables (SELECT / WITH ... SELECT only).\n"
            "- Wrap your single final SQL query inside exactly one ```sql ... ``` code block."
        )


def _generate_db_data(rng: random.Random, id_offset: int = 0) -> Dict[str, List[Tuple[Any, ...]]]:
    """Generate a realistic, internally consistent synthetic MiniShop database."""
    n_customers = rng.randint(12, 16)
    n_products = rng.randint(15, 20)
    n_orders = rng.randint(28, 40)

    # Customers: ensure every city and every tier appears multiple times
    customers: List[Tuple[Any, ...]] = []
    used_names = set()
    for i in range(n_customers):
        cid = id_offset + i + 1
        while True:
            cname = f"{rng.choice(LAST_NAMES)} {rng.choice(FIRST_NAMES)} {cid}"
            if cname not in used_names:
                used_names.add(cname)
                break
        city = CITIES_POOL[i % len(CITIES_POOL)] if i < len(CITIES_POOL) * 2 else rng.choice(CITIES_POOL)
        tier = TIERS[i % len(TIERS)] if i < len(TIERS) * 2 else rng.choice(TIERS)
        signup_year = rng.choice([2022, 2023, 2024, 2025])
        customers.append((cid, cname, city, tier, signup_year))

    # Products: ensure at least 3 products per category
    products: List[Tuple[Any, ...]] = []
    pid_counter = id_offset + 101
    for cat_idx, cat in enumerate(CATEGORIES):
        pool = list(PRODUCT_CATALOG[cat])
        rng.shuffle(pool)
        count_for_cat = 3 + (1 if cat_idx < (n_products - 15) else 0)
        for p_idx in range(count_for_cat):
            base_name, lo, hi = pool[p_idx % len(pool)]
            price = rng.randrange(lo, hi + 1, 10)
            # Mix low and high stock so T09 has both matching and non-matching products
            stock = rng.randint(1, 12) if rng.random() < 0.45 else rng.randint(15, 50)
            products.append((pid_counter, f"{base_name} #{pid_counter}", cat, price, stock))
            pid_counter += 1

    # Reserve 2-3 products that will NOT appear in completed orders (ensures T03 is non-empty)
    reserved_pids = set(p[0] for p in rng.sample(products, k=rng.randint(2, 3)))
    sellable_products = [p for p in products if p[0] not in reserved_pids]

    # Orders: spread across months of 2024 and 2025 with realistic status mix
    orders: List[Tuple[Any, ...]] = []
    order_items: List[Tuple[Any, ...]] = []
    item_id = id_offset + 1001
    status_weights = [0.58, 0.20, 0.12, 0.10]  # completed, cancelled, pending, refunded

    for i in range(n_orders):
        oid = id_offset + 501 + i
        cust = customers[i % n_customers] if i < n_customers else rng.choice(customers)
        year = 2025 if i < int(n_orders * 0.7) else 2024
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        order_date = f"{year:04d}-{month:02d}-{day:02d}"
        if i < len(TIERS) * 2:
            status = "completed"
        elif i < len(TIERS) * 2 + len(CITIES_POOL):
            status = "cancelled"
        else:
            status = rng.choices(STATUSES, weights=status_weights, k=1)[0]
        discount_pct = rng.choice(DISCOUNTS)
        orders.append((oid, cust[0], order_date, status, discount_pct))

        # Choose 1-4 distinct products per order
        n_items = rng.randint(1, 4)
        candidate_pool = sellable_products if status == "completed" else products
        chosen_products = rng.sample(candidate_pool, k=min(n_items, len(candidate_pool)))
        for prod in chosen_products:
            qty = rng.randint(1, 5)
            # Purchase-time price may occasionally differ from catalog price by +-10..30
            delta = rng.choice([0, 0, 0, -20, 20, -10, 10])
            line_price = max(50, prod[3] + delta)
            order_items.append((item_id, oid, prod[0], qty, line_price))
            item_id += 1

    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
    }


def create_sqlite_connection(data: Dict[str, List[Tuple[Any, ...]]], read_only: bool = False) -> sqlite3.Connection:
    """Create an in-memory SQLite connection populated with the given table rows."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_SQL)
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", data["customers"])
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", data["products"])
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", data["orders"])
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", data["order_items"])
    conn.commit()
    if read_only:
        conn.execute("PRAGMA query_only = ON;")
    return conn


def compute_db_fingerprint(conn: sqlite3.Connection) -> str:
    """Compute a deterministic SHA-256 fingerprint of all rows across all 4 tables."""
    h = hashlib.sha256()
    for table, order_col in (
        ("customers", "customer_id"),
        ("products", "product_id"),
        ("orders", "order_id"),
        ("order_items", "item_id"),
    ):
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY {order_col}").fetchall()
        h.update(f"{table}:{rows!r}\n".encode("utf-8"))
    return h.hexdigest()


def _run_reference_query(data: Dict[str, List[Tuple[Any, ...]]], sql: str) -> List[Tuple[Any, ...]]:
    conn = create_sqlite_connection(data, read_only=True)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def _build_template_task(
    template_id: str,
    rng: random.Random,
    public_data: Dict[str, List[Tuple[Any, ...]]],
    hidden_data: Dict[str, List[Tuple[Any, ...]]],
) -> Tuple[str, str, List[str], bool, str, Dict[str, Any]]:
    """Build (difficulty, question, expected_columns, ordered, reference_sql, params)."""

    if template_id == "T01_category_revenue_top":
        top_k = rng.choice([2, 3, 4])
        question = (
            f"Find the top {top_k} product categories by total net revenue from 'completed' orders. "
            "Net revenue per item is quantity * order_items.unit_price * (100 - orders.discount_pct) / 100.0. "
            "Round total_revenue to 2 decimal places. "
            f"Sort by total_revenue DESC, category ASC, and return top {top_k} rows."
        )
        sql = (
            "SELECT p.category, "
            "ROUND(SUM(oi.quantity * oi.unit_price * (100 - o.discount_pct) / 100.0), 2) AS total_revenue "
            "FROM orders o "
            "JOIN order_items oi ON o.order_id = oi.order_id "
            "JOIN products p ON oi.product_id = p.product_id "
            "WHERE o.status = 'completed' "
            "GROUP BY p.category "
            "ORDER BY total_revenue DESC, p.category ASC "
            f"LIMIT {top_k};"
        )
        return ("medium", question, ["category", "total_revenue"], True, sql, {"top_k": top_k})

    if template_id == "T02_city_high_spenders":
        city = rng.choice(CITIES_POOL)
        threshold = rng.choice([1000, 1500, 2000, 2500])
        question = (
            f"List customers from city '{city}' whose total net spending on 'completed' orders "
            f"is strictly greater than {threshold}. "
            "Net spending per item is quantity * order_items.unit_price * (100 - orders.discount_pct) / 100.0. "
            "Round total_spent to 2 decimal places. "
            "Sort by total_spent DESC, name ASC."
        )
        sql = (
            "SELECT c.name, "
            "ROUND(SUM(oi.quantity * oi.unit_price * (100 - o.discount_pct) / 100.0), 2) AS total_spent "
            "FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id "
            "JOIN order_items oi ON o.order_id = oi.order_id "
            f"WHERE c.city = '{city}' AND o.status = 'completed' "
            "GROUP BY c.customer_id, c.name "
            f"HAVING SUM(oi.quantity * oi.unit_price * (100 - o.discount_pct) / 100.0) > {threshold} "
            "ORDER BY total_spent DESC, c.name ASC;"
        )
        return ("medium", question, ["name", "total_spent"], True, sql, {"city": city, "threshold": threshold})

    if template_id == "T03_never_sold_completed":
        question = (
            "List all products that have NEVER appeared in any 'completed' order "
            "(products that only appeared in cancelled/pending/refunded orders or were never ordered at all MUST be included). "
            "Sort by product_id ASC."
        )
        sql = (
            "SELECT p.product_id, p.name, p.category "
            "FROM products p "
            "WHERE NOT EXISTS ("
            "    SELECT 1 FROM order_items oi "
            "    JOIN orders o ON oi.order_id = o.order_id "
            "    WHERE oi.product_id = p.product_id AND o.status = 'completed'"
            ") "
            "ORDER BY p.product_id ASC;"
        )
        return ("medium", question, ["product_id", "name", "category"], True, sql, {})

    if template_id == "T04_above_category_avg_price":
        min_stock = rng.choice([5, 10, 15])
        question = (
            "Find all products whose catalog unit_price is strictly greater than the average catalog unit_price "
            f"of their own category, AND whose stock_qty >= {min_stock}. "
            "Sort by product_id ASC."
        )
        sql = (
            "SELECT p.product_id, p.name, p.category, p.unit_price "
            "FROM products p "
            "WHERE p.stock_qty >= "
            f"{min_stock} "
            "AND p.unit_price > ("
            "    SELECT AVG(p2.unit_price) FROM products p2 WHERE p2.category = p.category"
            ") "
            "ORDER BY p.product_id ASC;"
        )
        return (
            "medium",
            question,
            ["product_id", "name", "category", "unit_price"],
            True,
            sql,
            {"min_stock": min_stock},
        )

    if template_id == "T05_multi_category_customers":
        min_cats = rng.choice([2, 3])
        question = (
            f"Find customers who purchased products from at least {min_cats} distinct categories "
            "across their 'completed' orders. "
            "Return customer_id, name, and distinct_categories (count of distinct categories). "
            "Sort by distinct_categories DESC, customer_id ASC."
        )
        sql = (
            "SELECT c.customer_id, c.name, COUNT(DISTINCT p.category) AS distinct_categories "
            "FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id "
            "JOIN order_items oi ON o.order_id = oi.order_id "
            "JOIN products p ON oi.product_id = p.product_id "
            "WHERE o.status = 'completed' "
            "GROUP BY c.customer_id, c.name "
            f"HAVING COUNT(DISTINCT p.category) >= {min_cats} "
            "ORDER BY distinct_categories DESC, c.customer_id ASC;"
        )
        return (
            "medium",
            question,
            ["customer_id", "name", "distinct_categories"],
            True,
            sql,
            {"min_cats": min_cats},
        )

    if template_id == "T06_city_cancel_rate":
        min_orders = rng.choice([3, 4, 5])
        question = (
            f"For each customer city that has at least {min_orders} total orders (all statuses combined), "
            "compute total_orders, cancelled_orders (number of orders with status = 'cancelled'), "
            "and cancel_rate_pct = ROUND(100.0 * cancelled_orders / total_orders, 2). "
            "Sort by cancel_rate_pct DESC, city ASC."
        )
        sql = (
            "SELECT c.city, "
            "COUNT(o.order_id) AS total_orders, "
            "SUM(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_orders, "
            "ROUND(100.0 * SUM(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) / COUNT(o.order_id), 2) AS cancel_rate_pct "
            "FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id "
            "GROUP BY c.city "
            f"HAVING COUNT(o.order_id) >= {min_orders} "
            "ORDER BY cancel_rate_pct DESC, c.city ASC;"
        )
        return (
            "hard",
            question,
            ["city", "total_orders", "cancelled_orders", "cancel_rate_pct"],
            True,
            sql,
            {"min_orders": min_orders},
        )

    if template_id == "T07_tier_avg_order_value":
        question = (
            "For each customer tier, compute the number of 'completed' orders (order_count) "
            "and the average order net value (avg_order_value, rounded to 2 decimal places). "
            "Important: first sum the net line revenues (quantity * order_items.unit_price * (100 - orders.discount_pct) / 100.0) "
            "for each completed order, then average across orders in that tier (do NOT average individual order_items). "
            "Sort by avg_order_value DESC, tier ASC."
        )
        sql = (
            "WITH order_totals AS ("
            "    SELECT o.order_id, c.tier, "
            "    SUM(oi.quantity * oi.unit_price * (100 - o.discount_pct) / 100.0) AS order_net "
            "    FROM orders o "
            "    JOIN customers c ON o.customer_id = c.customer_id "
            "    JOIN order_items oi ON o.order_id = oi.order_id "
            "    WHERE o.status = 'completed' "
            "    GROUP BY o.order_id, c.tier"
            ") "
            "SELECT tier, COUNT(order_id) AS order_count, ROUND(AVG(order_net), 2) AS avg_order_value "
            "FROM order_totals "
            "GROUP BY tier "
            "ORDER BY avg_order_value DESC, tier ASC;"
        )
        return ("hard", question, ["tier", "order_count", "avg_order_value"], True, sql, {})

    if template_id == "T08_monthly_revenue_above_avg":
        year = rng.choice(["2024", "2025"])
        question = (
            f"Considering only 'completed' orders in year {year} (order_date starting with '{year}-'), "
            "compute monthly net revenue grouped by month ('YYYY-MM' via substr(order_date, 1, 7)). "
            "Return only months whose net revenue is strictly greater than the average monthly net revenue "
            f"across all months that had at least one completed order in {year}. "
            "Round revenue to 2 decimal places. Sort by month ASC."
        )
        sql = (
            "WITH monthly AS ("
            "    SELECT substr(o.order_date, 1, 7) AS month, "
            "    SUM(oi.quantity * oi.unit_price * (100 - o.discount_pct) / 100.0) AS rev "
            "    FROM orders o "
            "    JOIN order_items oi ON o.order_id = oi.order_id "
            f"    WHERE o.status = 'completed' AND o.order_date LIKE '{year}-%' "
            "    GROUP BY substr(o.order_date, 1, 7)"
            ") "
            "SELECT month, ROUND(rev, 2) AS revenue "
            "FROM monthly "
            "WHERE rev > (SELECT AVG(rev) FROM monthly) "
            "ORDER BY month ASC;"
        )
        return ("hard", question, ["month", "revenue"], True, sql, {"year": year})

    if template_id == "T09_low_stock_hot_products":
        question = (
            "Find products whose total quantity sold across all 'completed' orders (total_sold) "
            "is strictly greater than their current stock_qty. "
            "Return product_id, name, stock_qty, and total_sold. "
            "Sort by (total_sold - stock_qty) DESC, product_id ASC."
        )
        sql = (
            "SELECT p.product_id, p.name, p.stock_qty, SUM(oi.quantity) AS total_sold "
            "FROM products p "
            "JOIN order_items oi ON p.product_id = oi.product_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE o.status = 'completed' "
            "GROUP BY p.product_id, p.name, p.stock_qty "
            "HAVING SUM(oi.quantity) > p.stock_qty "
            "ORDER BY (SUM(oi.quantity) - p.stock_qty) DESC, p.product_id ASC;"
        )
        return (
            "medium",
            question,
            ["product_id", "name", "stock_qty", "total_sold"],
            True,
            sql,
            {},
        )

    if template_id == "T10_top_customer_per_tier":
        question = (
            "For each customer tier, find the single customer with the highest total net spending "
            "on 'completed' orders (net spending per item = quantity * order_items.unit_price * (100 - orders.discount_pct) / 100.0). "
            "If there is a tie in total_spent within a tier, pick the customer with the smaller customer_id. "
            "Round total_spent to 2 decimal places. Return tier, customer_id, name, total_spent, sorted by tier ASC."
        )
        sql = (
            "WITH cust_spend AS ("
            "    SELECT c.tier, c.customer_id, c.name, "
            "    ROUND(SUM(oi.quantity * oi.unit_price * (100 - o.discount_pct) / 100.0), 2) AS total_spent "
            "    FROM customers c "
            "    JOIN orders o ON c.customer_id = o.customer_id "
            "    JOIN order_items oi ON o.order_id = oi.order_id "
            "    WHERE o.status = 'completed' "
            "    GROUP BY c.tier, c.customer_id, c.name"
            "), ranked AS ("
            "    SELECT tier, customer_id, name, total_spent, "
            "    ROW_NUMBER() OVER (PARTITION BY tier ORDER BY total_spent DESC, customer_id ASC) AS rn "
            "    FROM cust_spend"
            ") "
            "SELECT tier, customer_id, name, total_spent "
            "FROM ranked "
            "WHERE rn = 1 "
            "ORDER BY tier ASC;"
        )
        return ("hard", question, ["tier", "customer_id", "name", "total_spent"], True, sql, {})

    raise ValueError(f"Unknown template_id: {template_id}")


class SQLSandboxEnv:
    """MiniShop SQL Sandbox Environment implementing reset(seed), step(action), verify(state)."""

    ACTIONS_SPEC = "Single read-only SQLite SELECT/WITH query inside one ```sql ... ``` block."

    def __init__(self) -> None:
        self.task: Optional[TaskSpec] = None
        self.last_state: Optional[Dict[str, Any]] = None

    def reset(self, seed: int) -> TaskSpec:
        """Deterministically generate a solvable, non-degenerate task + dual snapshots."""
        template_id = TEMPLATE_IDS[seed % len(TEMPLATE_IDS)]
        # Deterministically retry minor salt if random params yield empty or identical results
        for attempt in range(50):
            pub_rng = random.Random(seed * 1009 + attempt * 37 + 11)
            hid_rng = random.Random(seed * 1009 + attempt * 37 + 1_000_003)
            task_rng = random.Random(seed * 7919 + attempt * 53 + 7)

            public_data = _generate_db_data(pub_rng, id_offset=0)
            hidden_data = _generate_db_data(hid_rng, id_offset=5000)

            diff, question, cols, ordered, ref_sql, params = _build_template_task(
                template_id, task_rng, public_data, hidden_data
            )
            pub_rows = _run_reference_query(public_data, ref_sql)
            hid_rows = _run_reference_query(hidden_data, ref_sql)

            # Guarantee task solvability & hidden-snapshot discrimination
            if len(pub_rows) > 0 and len(hid_rows) > 0 and pub_rows != hid_rows:
                self.task = TaskSpec(
                    seed=seed,
                    template_id=template_id,
                    difficulty=diff,
                    question=question,
                    expected_columns=cols,
                    ordered=ordered,
                    reference_sql=ref_sql,
                    public_data=public_data,
                    hidden_data=hidden_data,
                    params=params,
                )
                self.last_state = None
                return self.task

        raise RuntimeError(f"Failed to construct valid non-degenerate task for seed={seed}, template={template_id}")

    def reference_solution(self) -> str:
        if self.task is None:
            raise RuntimeError("Call reset(seed) before reference_solution().")
        return f"```sql\n{self.task.reference_sql}\n```"

    def step(self, raw_action: str, verifier_version: str = "v2") -> Dict[str, Any]:
        """Execute a model's raw output against the current task environment and return state."""
        if self.task is None:
            raise RuntimeError("Call reset(seed) before step().")
        from src.verifier import verify_output

        result = verify_output(self.task, raw_action, version=verifier_version)
        self.last_state = {
            "seed": self.task.seed,
            "template_id": self.task.template_id,
            "raw_action": raw_action,
            "verifier_version": verifier_version,
            "result": result,
        }
        return self.last_state

    def verify(self, state: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        """Return (passed, reason) for the given state (or last step state)."""
        st = state if state is not None else self.last_state
        if st is None:
            raise RuntimeError("No state available. Call step() first.")
        res = st["result"]
        return res.passed, res.reason
