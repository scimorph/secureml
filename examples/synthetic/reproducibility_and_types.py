"""
Get the same synthetic table again, with the same column types, and with more rows.

A sports club wants test data for its booking software. The software is strict about types
(whole numbers that may be missing, ordered membership levels, dates), the automated tests
need identical data in every run, and the load test needs far more rows than the club has
members. The script checks how well generate_synthetic_data does in each respect.

Run:  python examples/synthetic/reproducibility_and_types.py
"""

import contextlib
import io

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data

MEMBERS = 80
TRUE_MEAN_HEIGHT = 170.0


def make_members(seed=12):
    rng = np.random.default_rng(seed)
    n = MEMBERS
    return pd.DataFrame({
        "visits": rng.integers(0, 60, n),
        "height": rng.normal(TRUE_MEAN_HEIGHT, 9, n).round(1).astype("float32"),
        # pandas' nullable types "Int64" and "boolean" can hold missing values
        "children": pd.array(np.where(rng.random(n) < 0.3, None, rng.integers(0, 5, n)), dtype="Int64"),
        "newsletter": pd.array(np.where(rng.random(n) < 0.2, None, rng.random(n) < 0.6), dtype="boolean"),
        "smoker": rng.random(n) < 0.2,
        "level": pd.Categorical(
            rng.choice(["basic", "plus", "gold"], n, p=[0.6, 0.3, 0.1]),
            categories=["basic", "plus", "gold"], ordered=True,
        ),
        "joined": pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1200, n), unit="D"),
    })


def generate(members, rows, method, seed=None):
    # This table has no direct identifiers. An empty list also turns off the automatic search.
    # The copula options select SecureML's own copula; its progress message is not shown here.
    options = {"handle_missing": "median"} if method == "copula" else {}
    with contextlib.redirect_stdout(io.StringIO()):
        return generate_synthetic_data(
            members, num_samples=rows, method=method, sensitive_columns=[], seed=seed, **options
        )


def main():
    members = make_members()

    print("1. The same seed gives the same table")
    for method in ("simple", "statistical", "copula"):
        first = generate(members, 200, method, seed=42)
        np.random.random(1000)  # what other code draws in between does not matter
        again = generate(members, 200, method, seed=42)
        other = generate(members, 200, method, seed=43)
        print(f"   {method:12} seed 42 twice: {'same' if first.equals(again) else 'different'}, "
              f"seed 43: {'same' if first.equals(other) else 'different'}")
        assert first.equals(again) and not first.equals(other)
    # The seed is set on NumPy's global generator, which other code may be using
    generate(members, 10, "simple", seed=42)
    after_first = np.random.random()
    generate(members, 10, "simple", seed=42)
    assert np.random.random() == after_first
    print("   Note: this also restarts np.random for the rest of your program.")

    print("\n2. Column types and share of missing values")
    tables = {method: generate(members, 1000, method, seed=1) for method in ("simple", "statistical", "copula")}
    print(f"   {'':11}{'original':>21}" + "".join(f"{name:>21}" for name in tables))
    for column in members:
        cells = [f"{t[column].dtype} {t[column].isna().mean():.0%}" for t in (members, *tables.values())]
        print(f"   {column:11}" + "".join(f"{cell:>21}" for cell in cells))
    for method in ("statistical", "copula"):
        # Comparing the dtypes themselves also compares the categories and their order
        assert tables[method].dtypes.to_dict() == members.dtypes.to_dict()
        assert (tables[method]["joined"].dt.normalize() == tables[method]["joined"]).all()
    statistical = tables["statistical"]
    for column in ("children", "newsletter"):
        assert abs(statistical[column].isna().mean() - members[column].isna().mean()) < 0.02
    print("   simple: changes some types and never returns missing values.")
    print("   copula: keeps the types, but fills in missing values (handle_missing).")
    print("   statistical: keeps both, here. In numeric columns with more than 20 different")
    print("   values, and in dates, it does not reproduce missing values either.")

    print("\n3. Many more rows than the template")
    large = generate(members, 50_000, "statistical", seed=5)
    assert len(large) == 50_000 and large.dtypes.to_dict() == members.dtypes.to_dict()
    assert large["visits"].between(members["visits"].min(), members["visits"].max()).all()
    print(f"   {len(members)} members -> {len(large)} rows, {large['visits'].nunique()} different visit counts")
    real_mean, large_mean = members["height"].mean(), large["height"].mean()
    print(f"   mean height: true {TRUE_MEAN_HEIGHT:.2f}, {len(members)} members {real_mean:.2f}, synthetic {large_mean:.2f}")
    assert abs(large_mean - real_mean) < 0.3
    print("   The synthetic mean repeats the sampling error of the 80 members. More rows help a load")
    print("   test, but they add no knowledge: do not calculate confidence intervals from them.")
    print("\nSynthetic is not the same as anonymous: the smallest and largest values and rare categories")
    print("come from real members, and no method here gives a formal privacy guarantee.")


if __name__ == "__main__":
    main()
