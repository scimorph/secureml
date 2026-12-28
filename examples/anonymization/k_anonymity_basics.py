"""k-anonymity with the default settings, on an HR table.

An HR department wants to hand a table of salaries to an analyst. Names are easy to remove, but
someone who knows a colleague's age, city and start date could still find that colleague's row.
k-anonymity makes the values of such columns coarser until every combination is shared by at
least k people.

Run it from any folder:

    python examples/anonymization/k_anonymity_basics.py
"""

from collections import Counter

import numpy as np
import pandas as pd

from secureml import anonymize

K = 5
DIRECT_IDENTIFIERS = ["name", "email"]
SENSITIVE = ["salary", "rating"]


def make_employees(n=2000, seed=7):
    """Invent a table of employees."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2010-01-01") + pd.to_timedelta(rng.integers(0, 5000, n), unit="D")
    return pd.DataFrame(
        {
            "name": [f"Employee {i:03d}" for i in range(n)],
            "email": [f"employee{i:03d}@example.com" for i in range(n)],
            "age": rng.integers(21, 66, n),
            "city": rng.choice(["Springfield", "Rivertown", "Lakeside", "Hilltop"], n, p=[0.5, 0.3, 0.19, 0.01]),
            "start_date": start,
            "salary": rng.normal(58000, 12000, n).round(-2),
            "rating": rng.integers(1, 6, n),
        }
    )


def group_sizes(table, columns):
    """Count the people per combination of values in plain Python, without help from the library."""
    return Counter(tuple(str(value) for value in row) for row in table[columns].to_numpy(dtype=object))


def main():
    employees = make_employees()

    # k-anonymity is for columns that identify people in combination. Columns that identify them
    # on their own have no use in the release, so leave them out.
    table = employees.drop(columns=DIRECT_IDENTIFIERS)
    quasi_identifiers = [col for col in table.columns if col not in SENSITIVE]

    # Every column that is not listed as sensitive is treated as a quasi-identifier
    released = anonymize(table, method="k-anonymity", k=K, sensitive_columns=SENSITIVE)

    print("Original rows:")
    print(table.head(5).to_string())
    print("\nThe same rows after k-anonymity (a number is the lower end of its range):")
    print(released.loc[released.index.intersection(table.index[:5])].to_string())

    before, after = group_sizes(table, quasi_identifiers), group_sizes(released, quasi_identifiers)
    unique_before = sum(size == 1 for size in before.values())
    print(f"\nCombinations of {', '.join(quasi_identifiers)}:")
    print(f"  original: {len(before)} combinations, {unique_before} of them belong to a single person")
    print(f"  released: {len(after)} combinations, the smallest is shared by {min(after.values())} people")

    suppressed = int((released["city"] == "[SUPPRESSED]").sum())
    print(f"  rows with suppressed values: {suppressed}, rows removed: {len(table) - len(released)}")

    kept = released[released["city"] != "[SUPPRESSED]"]
    print("\nDistinct values per column, original -> released (without the suppressed rows):")
    for col in quasi_identifiers:
        print(f"  {col}: {table[col].nunique()} -> {kept[col].nunique()}")

    # The sensitive columns are released unchanged, so statistics on them stay useful
    print(f"\nMean salary: {table['salary'].mean():.0f} -> {released['salary'].mean():.0f}")

    assert min(after.values()) >= K, "a group is smaller than k"
    assert released["salary"].equals(table.loc[released.index, "salary"])
    assert len(table) - len(released) < K

    # k-anonymity hides which row is yours, not what your group has in common
    same_rating = released.groupby(quasi_identifiers)["rating"].nunique().eq(1).sum()
    print(f"\nGroups in which everyone has the same rating: {same_rating}")
    print("A group like that would reveal the rating of all its members, however large k is. The row index")
    print("and the exact salaries can also identify people who know them from another source,")
    print("so reset the index and round the salaries before you share a table like this.")


if __name__ == "__main__":
    main()
