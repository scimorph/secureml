"""Which columns does generate_synthetic_data treat as sensitive, and how do you control it?

Sensitive columns get invented values. Other text columns are sampled from the real values, so
a sensitive column that is overlooked ends up in the "synthetic" table as it is. The example
uses a table of an invented clinic to show

- how the automatic detection scores columns and what it misses with the default settings
- the settings confidence_threshold, sample_size and auto_detect
- why a list of your own in sensitive_columns is the safe choice

Run:  python examples/synthetic/sensitivity_detection.py
No optional extras are needed.
"""

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data

# Not part of the public API, but the only way to see the decision before generating data
from secureml.synthetic import _identify_sensitive_columns

FIRST = ["Ann", "Bob", "Carla", "David", "Emma", "Farid"]
LAST = ["Testson", "Sampleton", "Fakeman", "Demoski", "Mockford"]


def make_clients(rows=300, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "client_name": [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(rows)],
            "email": [f"client{i}@example.com" for i in range(rows)],
            # 4 of 10 people left an address
            "contact": [f"family{i}@example.org" if rng.random() < 0.4 else "-" for i in range(rows)],
            "diagnosis": rng.choice(["asthma", "diabetes", "migraine"], rows),
            "salary": rng.integers(30000, 90000, rows),
            "page_views": rng.integers(1, 50, rows),
            "remarks": [f"Ask client{i}@example.com" if i % 10 == 0 else f"Seen at visit {i}" for i in range(rows)],
        }
    )


def copied(real, synthetic):
    """Text columns in which every value in the synthetic table is a real one."""
    text = [col for col in real if not pd.api.types.is_numeric_dtype(real[col])]
    return [col for col in text if synthetic[col].isin(real[col]).all()]


def generate(real, **options):
    return generate_synthetic_data(real, num_samples=200, method="simple", seed=0, **options)


def main():
    real = make_clients()
    must_be_replaced = ["client_name", "email", "contact", "diagnosis", "salary", "remarks"]

    print("1. confidence_threshold (columns taken as sensitive)")
    # The column name counts for 40% of the score and the content for 60%. The default threshold
    # is 0.5, so a suspicious name alone is never enough, and numbers are only judged by name.
    np.random.seed(0)  # The detection looks at a random sample
    detected = {
        threshold: _identify_sensitive_columns(real, sample_size=300, confidence_threshold=threshold)
        for threshold in (0.5, 0.3, 0.2)
    }
    for threshold, columns in detected.items():
        print(f"  {threshold}: {', '.join(columns)}")
    assert not {"diagnosis", "salary"} & set(detected[0.5])
    assert {"diagnosis", "salary"} <= set(detected[0.3])
    print("  0.5 is the default and misses diagnosis and salary.")
    print("  0.2 also takes page_views, because its name contains 'age'.")
    print("  remarks is missed by all: few rows contain an address, and the name says nothing.")
    assert "page_views" in detected[0.2] and "page_views" not in detected[0.3]
    assert not any("remarks" in columns for columns in detected.values())

    print("\n2. sample_size (how often 'contact' is detected in 50 tries)")
    for size in (5, 100, 300):
        hits = 0
        for seed in range(50):
            np.random.seed(seed)
            hits += "contact" in _identify_sensitive_columns(real, sample_size=size)
        print(f"  {size} rows: {hits}")
    assert hits == 50  # All rows were examined
    print("  The default is 100. Use the size of the table unless it is very large.")

    print("\n3. Text columns that are copies of real values in the synthetic table")
    runs = {
        "default settings": {},
        "threshold 0.3, all rows": {
            "sensitivity_detection": {"confidence_threshold": 0.3, "sample_size": len(real)}
        },
        "auto_detect False, no list": {"sensitivity_detection": {"auto_detect": False}},
        "sensitive_columns given": {"sensitive_columns": must_be_replaced},
    }
    results = {label: generate(real, **options) for label, options in runs.items()}
    leaks = {label: copied(real, result) for label, result in results.items()}
    for label, columns in leaks.items():
        print(f"  {label}: {', '.join(columns) or 'none'}")
    assert "diagnosis" in leaks["default settings"]
    assert leaks["threshold 0.3, all rows"] == ["remarks"]
    assert len(leaks["auto_detect False, no list"]) == 5
    assert leaks["sensitive_columns given"] == []

    print("\n4. A list replaces the detection, it does not add to it")
    only_email = generate(real, sensitive_columns=["email"])
    print(f"  sensitive_columns=['email'] leaves real values in: {', '.join(copied(real, only_email))}")
    assert "client_name" in copied(real, only_email)
    try:
        generate(real, sensitive_columns=["e_mail"])
    except ValueError as error:
        print(f"  A misspelled name is an error: {error}")
    else:
        raise AssertionError("an unknown column must be rejected")

    safe = results["sensitive_columns given"]
    print("\nWith the complete list:")
    print(safe.head(3).to_string(index=False))
    print("\nUse the detection to find candidates, then write the list yourself and include free text.")


if __name__ == "__main__":
    main()
