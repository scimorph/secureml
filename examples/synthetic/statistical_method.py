"""Generate synthetic orders with the "statistical" method and its options.

Use case: a web shop wants realistic order data for a dashboard prototype. Order values
are skewed (many small orders, a few very large ones), and there are categories, dates
and store numbers.

The example shows what the method keeps, what it does not keep, and what these options do:
- categorical_threshold: up to this many different values, a column is a set of labels
- preserve_dtypes: return the column types of the original table
- preserve_outliers and handle_skewness: accepted, but without effect at the moment

Run:  python examples/synthetic/statistical_method.py
No optional extras are needed.
"""

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data

ROWS = 1000


def make_orders() -> pd.DataFrame:
    """Build invented orders."""
    rng = np.random.default_rng(3)
    order_value = rng.lognormal(mean=3.5, sigma=1.0, size=ROWS).round(2)
    # Larger orders weigh more, with a lot of variation
    weight = (order_value**0.5 * rng.lognormal(0, 0.5, ROWS)).round(3)
    return pd.DataFrame(
        {
            "email": [f"buyer{i}@example.com" for i in range(ROWS)],
            "order_value": order_value,
            "weight_kg": weight,
            "items": rng.poisson(12, ROWS).astype("int32") + 1,
            "store_number": rng.choice(np.arange(100, 400, 10), ROWS),  # 30 stores
            "channel": pd.Categorical(rng.choice(["web", "app", "phone"], ROWS, p=[0.6, 0.35, 0.05])),
            "ordered_on": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, ROWS), "D"),
        }
    )


def generate(data: pd.DataFrame, **options) -> pd.DataFrame:
    return generate_synthetic_data(
        data, num_samples=ROWS, method="statistical", sensitive_columns=["email"], seed=11, **options
    )


def main() -> None:
    real = make_orders()
    synthetic = generate(real)
    assert list(synthetic.columns) == list(real.columns) and len(synthetic) == ROWS
    assert not synthetic["email"].isin(real["email"]).any()

    print("1. Skewed numbers: order_value")
    summary = pd.DataFrame(
        {
            name: {
                "median": col.median(),
                "mean": col.mean(),
                "95th percentile": col.quantile(0.95),
                "maximum": col.max(),
            }
            for name, col in [("real", real["order_value"]), ("synthetic", synthetic["order_value"])]
        }
    )
    print(summary.round(1).to_string())
    relative_error = (summary["synthetic"] / summary["real"] - 1).abs()
    assert relative_error.drop("maximum").max() < 0.15
    assert synthetic["order_value"].between(real["order_value"].min(), real["order_value"].max()).all()

    print("\n2. Links between columns (rank correlation)")
    pair = ["order_value", "weight_kg"]
    real_corr = real[pair].corr(method="spearman").iloc[0, 1]
    synthetic_corr = synthetic[pair].corr(method="spearman").iloc[0, 1]
    print(f"  order_value and weight_kg: real {real_corr:.2f}, synthetic {synthetic_corr:.2f}")
    print("  Only numeric columns are linked. Categories and dates are generated separately.")
    assert abs(real_corr - synthetic_corr) < 0.1

    print("\n3. Categories and dates")
    shares = pd.DataFrame(
        {
            "real": real["channel"].value_counts(normalize=True),
            "synthetic": synthetic["channel"].value_counts(normalize=True),
        }
    )
    print(shares.round(3).to_string())
    assert (shares["real"] - shares["synthetic"]).abs().max() < 0.01
    for name, dates in [("real", real["ordered_on"]), ("synthetic", synthetic["ordered_on"])]:
        print(f"  {name:<10}dates from {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
    assert synthetic["ordered_on"].between(real["ordered_on"].min(), real["ordered_on"].max()).all()
    # The generated dates have a time of day; remove it if the original has none
    synthetic["ordered_on"] = synthetic["ordered_on"].dt.normalize()

    print("\n4. categorical_threshold: numbers that are really labels")
    # There are 30 store numbers, more than the default threshold of 20, so they are
    # treated as quantities. Values between two stores can appear: stores that do not exist.
    labels = generate(real, categorical_threshold=30)
    invented = ~synthetic["store_number"].isin(real["store_number"])
    invented_labels = ~labels["store_number"].isin(real["store_number"])
    print(f"  threshold 20 (default): {invented.mean():.0%} of rows have an unknown store")
    print(f"  threshold 30:           {invented_labels.mean():.0%} of rows have an unknown store")
    assert invented.any() and not invented_labels.any()

    print("\n5. preserve_dtypes")
    plain = generate(real, preserve_dtypes=False)
    dtypes = pd.DataFrame({"real": real.dtypes, "True": synthetic.dtypes, "False": plain.dtypes})
    print(dtypes.loc[["items", "channel"]].astype(str).to_string())
    assert synthetic["items"].dtype == "int32" and synthetic["channel"].dtype == real["channel"].dtype
    assert plain["channel"].dtype != real["channel"].dtype

    print("\n6. Outliers")
    # These two options change nothing today. To remove outliers, limit the real data first.
    no_effect = generate(real, preserve_outliers=False, handle_skewness=False)
    same = no_effect.equals(generate(real))
    limit = real["order_value"].quantile(0.99)
    limited = generate(real.assign(order_value=real["order_value"].clip(upper=limit)))
    print(f"  preserve_outliers=False, handle_skewness=False gives the same table: {same}")
    print(f"  highest order after limiting the real data: {limited['order_value'].max():.1f}")
    assert same, "the options have an effect now: update this example"
    assert limited["order_value"].max() <= limit

    print(
        "\nThis is not proof of anonymity: each synthetic number equals or lies close to a real one, so"
        "\nan extreme order stays visible, and rare categories are kept. Limit outliers and merge"
        "\nrare categories before generating data that leaves the company."
    )


if __name__ == "__main__":
    main()
