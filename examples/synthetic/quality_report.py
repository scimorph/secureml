"""Compare synthetic data methods on usefulness and on closeness to the real records.

Good synthetic data looks like the original as a whole, but not like any single person in it.
This example measures both sides for a table of invented loan applicants:

- columns:      does every column have the right distribution? (0 is perfect)
- correlations: are the relationships between the numbers kept? (0 is perfect)
- distance:     how far is the nearest training record, for a typical synthetic row? Much less
  than for other real people ("other real rows") means that the rows are too close.
- closer to training: half of the real rows are kept back and never shown to the generator.
  A synthetic row should be equally likely to have its nearest real record in either half
  (about 50%). Far more than 50% means that training records were (nearly) copied.

A careless "generator" that only adds a little noise to real rows is included as a warning: its
accuracy looks excellent, and it gives everybody's data away.

Run:  python examples/synthetic/quality_report.py
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from secureml import generate_synthetic_data
from secureml.synthetic import SDV_AVAILABLE

NUMBERS = ["age", "income", "loan"]
ROWS = 1000


def make_applicants(n, seed=8):
    rng = np.random.default_rng(seed)
    age = rng.uniform(20, 70, n)
    income = np.exp(rng.normal(7.6 + age / 100, 0.35, n))  # skewed, rises with age
    return pd.DataFrame({
        "age": age.round(1),
        "income": income.round(2),
        "loan": (income * rng.normal(8, 2, n).clip(1)).round(2),
        "housing": np.where(rng.random(n) < age / 100, "owner", "tenant"),
    })


def noisy_copy(real, seed=8):
    """What not to do: real rows with 1% noise."""
    rng = np.random.default_rng(seed)
    copy = real.sample(ROWS, replace=True, random_state=seed).reset_index(drop=True)
    copy[NUMBERS] *= rng.normal(1, 0.01, (ROWS, len(NUMBERS)))
    return copy


def column_error(synthetic, real):
    """Largest difference between the cumulative distributions, averaged over the columns."""
    errors = []
    for column in NUMBERS:
        points = np.sort(np.concatenate([synthetic[column], real[column]]))
        parts = [np.searchsorted(np.sort(data[column]), points, side="right") / len(data)
                 for data in (synthetic, real)]
        errors.append(np.abs(parts[0] - parts[1]).max())
    shares = [data["housing"].value_counts(normalize=True) for data in (synthetic, real)]
    errors.append(shares[0].sub(shares[1], fill_value=0).abs().sum() / 2)
    return np.mean(errors)


def correlation_error(synthetic, real):
    """Average difference of the rank correlations between the numeric columns."""
    difference = (synthetic[NUMBERS].corr("spearman") - real[NUMBERS].corr("spearman")).abs()
    return difference.values[np.triu_indices(len(NUMBERS), k=1)].mean()


def closeness(synthetic, training, held_back):
    """Typical distance to the nearest training record, and how often that is the nearest one."""
    real = pd.concat([training, held_back])

    def coordinates(data):
        # Bring all columns to a similar scale, so that no single one decides the distance
        numbers = (data[NUMBERS] - real[NUMBERS].mean()) / real[NUMBERS].std()
        return np.column_stack([numbers, data["housing"] == "owner"])

    def nearest(data):
        search = NearestNeighbors(n_neighbors=1).fit(coordinates(data))
        return search.kneighbors(coordinates(synthetic))[0][:, 0]

    to_training = nearest(training)
    return np.median(to_training), (to_training < nearest(held_back)).mean()


def main():
    applicants = make_applicants(2 * ROWS)
    training, held_back = applicants.iloc[:ROWS], applicants.iloc[ROWS:]

    methods = ["simple", "statistical"] + (["sdv-copula"] if SDV_AVAILABLE else ["copula"])
    tables = {
        method: generate_synthetic_data(
            training, num_samples=ROWS, method=method, sensitive_columns=[], seed=8
        )
        for method in methods
    }
    tables["noisy copy (bad)"] = noisy_copy(training)
    # Real rows from the same population show which values are as good as it gets
    tables["other real rows"] = make_applicants(ROWS, seed=9)

    rows = {}
    for name, table in tables.items():
        distance, share = closeness(table, training, held_back)
        rows[name] = {
            "columns": column_error(table, training),
            "correlations": correlation_error(table, training),
            "distance": distance,
            "closer to training": share,
        }
    report = pd.DataFrame(rows).T
    shown = report.round(3).astype(object)
    shown["closer to training"] = [f"{share:.0%}" for share in report["closer to training"]]
    print(shown.to_string())

    good = report.loc[methods]
    copied = report.loc["noisy copy (bad)"]
    assert good["closer to training"].between(0.44, 0.56).all(), "a method copies training rows"
    assert copied["closer to training"] > 0.9 and copied["distance"] < good["distance"].min() / 2
    # "simple" draws every column by itself, so only the other methods can keep relationships
    assert good.loc["simple", "correlations"] > 0.3
    assert (good.drop(index="simple")["correlations"] < 0.1).all()
    assert copied["columns"] < 0.05, "the copy is accurate, so accuracy alone proves nothing"

    print("""
The simple method loses the correlations; the other methods keep them. Accuracy cannot tell the
noisy copy from a good method, only the last two columns can. They describe the table as a
whole: a single unusual person may still be recognisable, and nothing here is a guarantee such
as differential privacy.""")


if __name__ == "__main__":
    main()
