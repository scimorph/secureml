"""Train on synthetic data, test on real data: is the synthetic table good enough for a model?

Use case: an internet provider wants to give an outside developer data to build a model that
predicts which customers cancel. The developer only gets synthetic rows. Before sending them,
the provider trains the same model on real and on synthetic data and tests both on real
customers who were used for neither.

The example compares three ways to generate the rows. A table can look right column by column
and still be useless for this purpose, because the link to the predicted column is lost.

Run:  python examples/synthetic/train_synthetic_test_real.py
SDV is installed with SecureML, except on Python 3.15; without it, one method is left out.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from secureml import generate_synthetic_data
from secureml.synthetic import SDV_AVAILABLE

TARGET = "cancelled"
NUMBERS = ["months_as_customer", "monthly_fee", "support_calls"]
MODELS = {
    "logistic": LogisticRegression(),
    "forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=0),
}


def make_customers(n=4000, seed=21):
    """Invent customers. Short contracts, many support calls and high fees lead to cancellations."""
    rng = np.random.default_rng(seed)
    months = rng.gamma(2.0, 15.0, n).round()
    calls = rng.poisson(1.5, n)
    fee = rng.normal(40, 10, n).clip(15).round(2)
    contract = rng.choice(["monthly", "yearly"], n, p=[0.4, 0.6])
    score = -1.6 - 0.04 * months + 0.6 * calls + 0.04 * (fee - 40) + 1.2 * (contract == "monthly")
    return pd.DataFrame(
        {
            "months_as_customer": months,
            "monthly_fee": fee,
            "support_calls": calls,
            "contract": contract,
            TARGET: (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int),
        }
    )


def generate(data, rows, method):
    # There are no names or addresses in this table. Remove or list them (sensitive_columns) if
    # yours has some.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SDV recommends saving its metadata
        return generate_synthetic_data(data, num_samples=rows, method=method, sensitive_columns=[], seed=1)


def generate_per_class(data, method):
    """Generate the rows of each class separately, so that the differences between them survive."""
    parts = [
        generate(group.drop(columns=TARGET), len(group), method).assign(**{TARGET: label})
        for label, group in data.groupby(TARGET)
    ]
    return pd.concat(parts, ignore_index=True)


def score(train, test):
    """Train each model on one table and measure it on another. 0.5 is guessing, 1.0 is perfect."""
    result = {}
    for name, model in MODELS.items():
        columns = make_column_transformer(
            (StandardScaler(), NUMBERS), (OneHotEncoder(handle_unknown="ignore"), ["contract"])
        )
        pipeline = make_pipeline(columns, model).fit(train.drop(columns=TARGET), train[TARGET])
        result[name] = roc_auc_score(test[TARGET], pipeline.predict_proba(test.drop(columns=TARGET))[:, 1])
    return result


def main():
    customers = make_customers()
    # Split first. If the generator saw the test customers, the test would be too optimistic.
    train, test = train_test_split(customers, test_size=0.4, random_state=0, stratify=customers[TARGET])

    tables = {
        "real": train,
        "statistical": generate(train, len(train), "statistical"),
        "statistical, per class": generate_per_class(train, "statistical"),
    }
    if SDV_AVAILABLE:
        tables["sdv-copula"] = generate(train, len(train), "sdv-copula")
    else:
        print("Without sdv-copula, as SDV is not installed (it does not support Python 3.15 yet).\n")

    rows = {}
    for name, table in tables.items():
        rows[name] = {
            "cancelled": table[TARGET].mean(),
            "mean calls": table["support_calls"].mean(),
            **{f"AUC {model}": value for model, value in score(table, test).items()},
        }
    results = pd.DataFrame(rows).T
    print(f"Models trained on {len(train)} rows of each kind, tested on {len(test)} real customers:")
    print(results.round(3).to_string())

    auc = results[[f"AUC {name}" for name in MODELS]]
    assert auc.loc["real"].min() > 0.75
    # All tables have about the right averages ...
    assert (results["cancelled"] - results.loc["real", "cancelled"]).abs().max() < 0.05
    assert (results["mean calls"] - results.loc["real", "mean calls"]).abs().max() < 0.2
    # ... but only some are of use to the developer
    loss = auc.loc["real"] - auc
    assert loss.loc["statistical"].min() > 0.15
    assert loss.loc["statistical, per class"].max() < 0.05

    print("\nThe statistical method links numbers with each other, but not with categories, and a column")
    print("with two values counts as a category: the models learn nothing about cancellations from it.")
    print("Generating each class separately keeps the differences between the classes.")
    if SDV_AVAILABLE:
        print(f"sdv-copula models all columns together and loses {loss.loc['sdv-copula'].max():.3f} AUC at most.")

    print("\nA good score says nothing about privacy. The closer the synthetic rows are to the real ones,")
    print("the more they can reveal; per class, small classes are the most exposed. Check this separately.")


if __name__ == "__main__":
    main()
