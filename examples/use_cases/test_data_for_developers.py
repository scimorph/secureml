"""Fill a development database with two related synthetic tables.

Developers of a web shop need a database that behaves like the real one, but must not get
the customers' data. SecureML generates one table at a time and knows nothing about keys or
about rules that involve two tables. This script adds what is needed around it:

1. Personal columns get invented values, and the real customer numbers are not used at all.
2. Every synthetic order belongs to a synthetic customer, and customers have as many orders
   as real ones do, including customers without any order.
3. Links and rules across the tables hold: business customers place larger orders, and
   nobody orders before signing up.

The result is an SQLite file with foreign keys. (This file is an example, not a pytest test.)

Run:  python examples/use_cases/test_data_for_developers.py
No optional extras are needed.
"""

import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data

EXPORT_DAY = pd.Timestamp("2025-06-30")
SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, email TEXT NOT NULL UNIQUE,
    phone TEXT NOT NULL, segment TEXT NOT NULL, signed_up TEXT NOT NULL);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (customer_id),
    ordered_on TEXT NOT NULL, status TEXT NOT NULL, amount REAL NOT NULL CHECK (amount > 0));
"""


def make_real_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stand-in for the production tables. These people are invented too."""
    rng = np.random.default_rng(12)
    n = 400
    segment = rng.choice(["private", "business"], n, p=[0.8, 0.2])
    customers = pd.DataFrame(
        {
            "customer_id": 70_000 + rng.permutation(n),
            "full_name": [f"Testperson Number{i}" for i in range(n)],
            "email": [f"testperson{i}@example.com" for i in range(n)],
            "phone": [f"555-01{i % 100:02d}" for i in range(n)],
            "segment": segment,
            "signed_up": EXPORT_DAY - pd.to_timedelta(rng.integers(30, 1500, n), "D"),
        }
    )
    counts = rng.poisson(np.where(segment == "business", 8, 2))
    orders = customers.loc[customers.index.repeat(counts), ["customer_id", "segment", "signed_up"]]
    size = len(orders)
    typical = np.where(orders["segment"] == "business", 600, 45)
    days = ((EXPORT_DAY - orders["signed_up"]).dt.days * rng.random(size)).astype(int)
    orders["ordered_on"] = orders["signed_up"] + pd.to_timedelta(days, "D")
    orders["status"] = rng.choice(["delivered", "returned", "open"], size, p=[0.85, 0.1, 0.05])
    orders["amount"] = (typical * rng.lognormal(0, 0.5, size)).round(2)
    return customers, orders.drop(columns=["segment", "signed_up"]).reset_index(drop=True)


def synthetic_customers(real: pd.DataFrame, rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Leave out the real key, let SecureML invent the people, and number them from 1."""
    customers = generate_synthetic_data(
        real.drop(columns="customer_id"),
        num_samples=rows,
        method="statistical",
        sensitive_columns=["full_name", "email", "phone"],
        seed=1,
    )
    customers["signed_up"] = customers["signed_up"].dt.normalize()
    customers.insert(0, "customer_id", range(1, rows + 1))
    # The generated phone numbers look real, so some may belong to somebody, and generated
    # addresses can repeat. A test system must not call anybody, so use reserved values.
    customers["phone"] = [f"555-01{number:02d}" for number in rng.integers(0, 100, rows)]
    customers["email"] = [f"customer{i}@example.com" for i in customers["customer_id"]]
    return customers


def synthetic_orders(
    customers: pd.DataFrame,
    real_customers: pd.DataFrame,
    real_orders: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate the orders of each segment separately, which keeps their different amounts."""
    template = real_orders.merge(real_customers[["customer_id", "segment", "signed_up"]])
    # Replace the date by its position between sign-up (0) and export day (1). Any generated
    # position then gives a valid date, whichever customer the order goes to.
    membership = (EXPORT_DAY - template["signed_up"]).dt.days
    template["position"] = (template["ordered_on"] - template["signed_up"]).dt.days / membership
    orders_per_customer = (
        real_customers["customer_id"].map(real_orders["customer_id"].value_counts()).fillna(0)
    )

    parts = []
    for number, (segment, people) in enumerate(customers.groupby("segment")):
        real_counts = orders_per_customer[real_customers["segment"] == segment].astype(int)
        owners = people.loc[
            people.index.repeat(rng.choice(real_counts, len(people))), ["customer_id", "signed_up"]
        ].reset_index(drop=True)
        orders = generate_synthetic_data(
            template.loc[template["segment"] == segment, ["position", "status", "amount"]],
            num_samples=len(owners),
            method="statistical",
            sensitive_columns=[],
            seed=2 + number,
        )
        days = ((EXPORT_DAY - owners["signed_up"]).dt.days * orders["position"]).astype(int)
        orders["ordered_on"] = owners["signed_up"] + pd.to_timedelta(days, "D")
        orders["amount"] = orders["amount"].round(2)
        orders["customer_id"] = owners["customer_id"]
        parts.append(orders.drop(columns="position"))
    orders = pd.concat(parts).sort_values("ordered_on", ignore_index=True)
    orders.insert(0, "order_id", range(1, len(orders) + 1))
    return orders


def describe(customers: pd.DataFrame, orders: pd.DataFrame) -> dict[str, float]:
    joined = orders.merge(customers[["customer_id", "segment"]])
    median = joined.groupby("segment")["amount"].median()
    per_customer = len(orders) / len(customers)
    return {
        "orders per customer": per_customer,
        "customers without orders": 1 - orders["customer_id"].nunique() / len(customers),
        "median amount, private": median["private"],
        "median amount, business": median["business"],
        "share of returned orders": (orders["status"] == "returned").mean(),
    }


def main() -> None:
    real_customers, real_orders = make_real_tables()
    rng = np.random.default_rng(3)
    customers = synthetic_customers(real_customers, 1000, rng)
    orders = synthetic_orders(customers, real_customers, real_orders, rng)

    with tempfile.TemporaryDirectory() as folder:
        with closing(sqlite3.connect(Path(folder) / "dev.sqlite")) as database:
            database.execute("PRAGMA foreign_keys = ON")
            database.executescript(SCHEMA)
            for name, table in [("customers", customers), ("orders", orders)]:
                table = table.copy()
                for column in table.select_dtypes("datetime"):
                    table[column] = table[column].dt.strftime("%Y-%m-%d")
                # The database itself rejects unknown customers and repeated addresses
                table.to_sql(name, database, if_exists="append", index=False)
            print("Newest orders in the development database:")
            query = """SELECT order_id, full_name, segment, signed_up, ordered_on, amount
                FROM orders JOIN customers USING (customer_id) ORDER BY order_id DESC LIMIT 4"""
            print(pd.read_sql(query, database).to_string(index=False))
            too_early = database.execute(
                """SELECT count(*) FROM orders JOIN customers USING (customer_id)
                WHERE ordered_on < signed_up OR ordered_on > ?""",
                [f"{EXPORT_DAY:%Y-%m-%d}"],
            ).fetchone()[0]
            stored = database.execute("SELECT count(*) FROM orders").fetchone()[0]
    print(f"\n{len(customers)} customers and {stored} orders, {too_early} with an impossible date")
    assert stored == len(orders) and too_early == 0

    print("\nDoes it behave like the real data?")
    summary = pd.DataFrame(
        {"real": describe(real_customers, real_orders), "synthetic": describe(customers, orders)}
    )
    print(summary.round(2).to_string())
    assert ((summary["synthetic"] / summary["real"] - 1).abs() < 0.25).all()

    print("\nReal values in the synthetic tables")
    for column in ["customer_id", "full_name", "email"]:
        copies = int(customers[column].isin(real_customers[column]).sum())
        print(f"  {column:<12}{copies}")
        assert copies == 0
    same = orders.merge(real_orders, on=["ordered_on", "status", "amount"])
    print(f"  orders with the date, status and amount of a real order: {len(same)} of {len(orders)}")
    print("  Status, amount and date are generated independently, so such a match is a coincidence.")
    # Copied rows would show up as a large share. A few matches happen by chance, because
    # thousands of small amounts fall on a few hundred days.
    assert len(same) < 0.002 * len(orders)

    print(
        "\nThis suits development and testing. It is not proven to be anonymous: amounts and dates"
        "\nfollow the real ones closely, so an extreme order would stay visible. Keep the database"
        "\ninternal, and leave out free-text columns, which would be copied from the real table."
    )


if __name__ == "__main__":
    main()
