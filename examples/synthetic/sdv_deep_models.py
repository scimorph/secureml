"""Synthetic customers from deep models: methods "sdv-tvae", "sdv-ctgan" and "gan".

Mobile phone customers have two very different kinds of data use: a little, or a lot. The
copula method describes the overall pattern with one simple relationship per pair of columns.
Deep models can learn more complicated ones, but they need more time and more data.

- sdv-copula: try this first. Fast, and works with little data.
- sdv-tvae:   a sensible first deep model, but it can make rare categories even rarer.
- sdv-ctgan:  designed for unbalanced categories, but needs hundreds of epochs.
- gan:        old name. With SDV installed it runs sdv-ctgan, so choose sdv-ctgan directly.

The runs here are short to keep the example fast. For real work, leave epochs at its
default of 300 or more, and compare the result with the original as below.

Run:  python examples/synthetic/sdv_deep_models.py

SDV does not support Python 3.15 yet; the example ends with a message there.
"""

import os
import sys
import time

# From 500 rows, SDV prepares the data in several processes. Starting them takes longer than
# the work itself for a table this small. Must be set before the first model is trained.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data
from secureml.synthetic import SDV_AVAILABLE

PLANS = ["basic", "family", "business"]


def make_customers(n=1000, seed=5):
    """Invented customers. Within every plan there are light and heavy users."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(PLANS, n, p=[0.6, 0.3, 0.1])
    heavy = rng.random(n) < np.select([plan == "basic", plan == "family"], [0.1, 0.5], 0.9)
    gigabytes = np.where(heavy, rng.normal(60, 6, n), rng.normal(8, 2, n)).clip(0.1)
    return pd.DataFrame({
        "customer_name": [f"Customer {i}" for i in range(n)],
        "plan": plan,
        "gigabytes": gigabytes.round(1),
        "bill": (15 + 0.5 * gigabytes + rng.normal(0, 2, n)).round(2),
    })


def distances(synthetic, original):
    """Three differences to the original data; 0 is perfect."""
    def measure(data):
        plans = data.groupby("plan")["gigabytes"]
        return (
            data["plan"].value_counts(normalize=True).reindex(PLANS, fill_value=0),
            # Hardly any customer uses 20 to 40 GB: rows there show that the groups are blurred
            data["gigabytes"].between(20, 40).mean(),
            plans.agg(lambda used: (used > 34).mean()).reindex(PLANS, fill_value=0),
        )

    (shares, between, heavy), (true_shares, true_between, true_heavy) = map(
        measure, (synthetic, original)
    )
    return {
        "plan shares": (shares - true_shares).abs().sum() / 2,
        "use of 20-40 GB": abs(between - true_between),
        "heavy users per plan": (heavy - true_heavy).abs().mean(),
    }


def main():
    if not SDV_AVAILABLE:
        print("This example needs SDV, which is not installed (SDV has no Python 3.15 version yet).")
        sys.exit(0)

    customers = make_customers()

    def generate(method, **options):
        return generate_synthetic_data(
            customers,
            num_samples=1000,
            method=method,
            sensitive_columns=["customer_name"],  # replaced by invented names
            seed=5,
            **options,  # epochs, batch_size etc. go to the SDV model
        )

    # "gan" gives exactly the rows of "sdv-ctgan"
    short = {"epochs": 1, "batch_size": 100}
    assert generate("gan", **short).equals(generate("sdv-ctgan", **short))

    longer = {"epochs": 60, "batch_size": 100}
    runs = {
        "sdv-copula": ("sdv-copula", {}),
        "sdv-tvae, 1 epoch": ("sdv-tvae", short),
        "sdv-tvae, 60 epochs": ("sdv-tvae", longer),
        "sdv-ctgan, 60 epochs": ("sdv-ctgan", longer),
    }
    rows = {}
    for name, (method, options) in runs.items():
        start = time.perf_counter()
        synthetic = generate(method, **options)
        seconds = time.perf_counter() - start
        rows[name] = {**distances(synthetic, customers), "seconds": round(seconds, 1)}
        assert list(synthetic.columns) == list(customers.columns) and len(synthetic) == 1000
        assert not set(synthetic["customer_name"]) & set(customers["customer_name"])

    table = pd.DataFrame(rows).T
    print("\nDifference to the original data (0 is perfect)")
    print(table.round(3).to_string())

    copula, untrained, tvae = (table.loc[name] for name in list(runs)[:3])
    assert tvae["heavy users per plan"] < untrained["heavy users per plan"], "training must help"
    assert tvae["use of 20-40 GB"] < copula["use of 20-40 GB"] / 2
    assert copula["plan shares"] < 0.1
    print("""
The copula keeps the plan shares, but invents many customers between the light and heavy users.
The deep models keep the two groups apart, but get the plan shares wrong after so few epochs.
None of these methods gives a privacy guarantee: a model can memorise rare rows, so check the
output before you share it.""")


if __name__ == "__main__":
    main()
