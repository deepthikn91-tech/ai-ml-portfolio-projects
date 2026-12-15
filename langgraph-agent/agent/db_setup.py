"""Create and seed the sample SQLite database used by the sql_query tool.

Run once:  python -m agent.db_setup
"""
import sqlite3

from .tools import DB_PATH

PRODUCTS = [
    (1, "Wireless Mouse", "Accessories", 29.99, 140),
    (2, "Mechanical Keyboard", "Accessories", 89.50, 65),
    (3, "27-inch Monitor", "Displays", 219.00, 32),
    (4, "USB-C Dock", "Accessories", 129.99, 48),
    (5, "Laptop Stand", "Accessories", 45.00, 90),
    (6, "4K Webcam", "Displays", 119.95, 27),
]

ORDERS = [
    (1, 1, 3, "2026-11-02"),
    (2, 3, 1, "2026-11-03"),
    (3, 2, 2, "2026-11-05"),
    (4, 1, 5, "2026-11-09"),
    (5, 4, 2, "2026-11-12"),
    (6, 3, 4, "2026-11-15"),
    (7, 6, 1, "2026-11-18"),
    (8, 2, 1, "2026-11-21"),
]


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DROP TABLE IF EXISTS products")
        conn.execute("DROP TABLE IF EXISTS orders")
        conn.execute(
            "CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, "
            "category TEXT, price REAL, stock INTEGER)"
        )
        conn.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, product_id INTEGER, "
            "quantity INTEGER, order_date TEXT)"
        )
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", PRODUCTS)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", ORDERS)
    print(f"Sample database created at {DB_PATH}")


if __name__ == "__main__":
    main()
