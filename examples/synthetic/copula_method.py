"""Generate linked columns with the "copula" method and its options.

Use case: an insurer wants to test a pricing tool on invented contracts. The links between
age, premium and claims matter, and so do the shares of the regions.

A copula describes how columns move together, separately from the distribution of each
column. method="copula" uses the Gaussian copula of SDV if SDV is installed. As soon as
one of the options shown here is given, it uses SecureML's own implementation:
- copula_type and fit_method: how the links are measured
- handle_missing: what replaces missing numbers before the copula is fitted
- handle_skewness: transform skewed columns first

For new code "sdv-copula" is recommended. "copula" also works where SDV is missing.

Run:  python examples/synthetic/copula_method.py
No optional extras are needed.
"""

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data

ROWS = 1000
NUMBERS = ["age", "premium", "claims"]


def make_contracts() -> pd.DataFrame:
    """Build invented contracts. Some claim amounts are missing."""
    rng = np.random.default_rng(5)
    age = rng.integers(18, 85, ROWS)
    premium = 200 + 8 * age + rng.normal(0, 90, ROWS)
    claims = np.exp(4 + age / 40 + rng.normal(0, 0.6, ROWS))  # Skewed: a few are very large
    claims[rng.random(ROWS) < 0.1] = np.nan
    return pd.DataFrame(
        {
            "customer_name": [f"Testperson Number{i}" for i in range(ROWS)],
            "region": rng.choice(["north", "south", "west"], ROWS, p=[0.7, 0.25, 0.05]),
            "age": age,
            "premium": premium.round(2),
            "claims": claims.round(2),
        }
    )


def generate(data: pd.DataFrame, method: str = "copula", **options) -> pd.DataFrame:
    return generate_synthetic_data(
        data,
        num_samples=ROWS,
        method=method,
        sensitive_columns=["customer_name"],
        seed=21,
        **options,
    )


def links(data: pd.DataFrame) -> dict[str, float]:
    """Rank correlation of each pair of numeric columns."""
    corr = data[NUMBERS].corr(method="spearman")
    return {
        "age-premium": corr.loc["age", "premium"],
        "age-claims": corr.loc["age", "claims"],
        "premium-claims": corr.loc["premium", "claims"],
    }


def main() -> None:
    real = make_contracts()
    own = generate(real, copula_type="gaussian")
    results = {
        "real": real,
        "simple method": generate(real, method="simple"),
        "copula, default": generate(real),
        "copula, own implementation": own,
        "own, fit_method='spearman'": generate(real, fit_method="spearman"),
        "own, handle_skewness=False": generate(real, handle_skewness=False),
    }

    print("\n1. Links between the columns (rank correlation)")
    table = pd.DataFrame({name: links(data) for name, data in results.items()}).T
    print(table.round(2).to_string())
    difference = (table - table.loc["real"]).abs().max(axis=1)
    assert difference["simple method"] > 0.4, "the simple method should lose the links"
    assert difference.drop("simple method").max() < 0.15
    print("The copulas keep the links, but weaker. The options make little difference here.")

    print("\n2. Shares of the regions")
    shares = pd.DataFrame(
        {
            name: data["region"].value_counts(normalize=True)
            for name, data in results.items()
            if name in ("real", "copula, default", "copula, own implementation")
        }
    )
    print(shares.round(2).to_string())
    assert shares.sub(shares["real"], axis=0).abs().to_numpy().max() < 0.08

    print("\n3. handle_missing: some claims are missing")
    print(f"  real                   missing {real['claims'].isna().mean():.0%}")
    for option in ["mean", "median", "zero"]:
        claims = generate(real, handle_missing=option)["claims"]
        filler = {"mean": real["claims"].mean(), "median": real["claims"].median(), "zero": 0}[option]
        at_filler = np.isclose(claims, filler).mean()
        print(
            f"  handle_missing={option!r:<9}missing {claims.isna().mean():.0%}, "
            f"{at_filler:.0%} of rows equal the filled-in value {filler:.2f}"
        )
        assert claims.notna().all()
        assert 0.05 < at_filler < 0.15
    print("  Gaps are filled in, not reproduced, which distorts the distribution. Dropping incomplete")
    print("  rows first avoids that, but is only fair if the values are missing at random.")

    print("\n4. Privacy")
    assert not own["customer_name"].isin(real["customer_name"]).any()
    print("  customer_name: replaced by invented names")
    copied = own["premium"].isin(real["premium"]).mean()
    whole_rows = own[NUMBERS].merge(real[NUMBERS].dropna(), on=NUMBERS).shape[0]
    print(f"  premium: {copied:.0%} of the values also occur in the real data")
    print(f"  rows whose {', '.join(NUMBERS)} all match a real contract: {whole_rows}")
    assert whole_rows == 0
    print("  The own implementation picks amounts between neighbouring real ones, so an extreme amount")
    print("  can still point to a person. Neither variant gives a formal guarantee such as an epsilon.")


if __name__ == "__main__":
    main()
