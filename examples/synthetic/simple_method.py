"""Make demo data with the "simple" method, replacing sensitive columns by fake values.

Use case: a clinic wants a table that looks like its patient list, so that a
contractor can build and test a booking screen without receiving the real one.

The "simple" method works column by column:
- sensitive text columns get invented values, chosen by column name (name, email, ssn...);
- sensitive number columns get random numbers from about the same range;
- other columns keep their distribution, but links between columns are lost.

Text columns that are NOT listed as sensitive are sampled from the real values, so
every column that can identify somebody has to be listed. This example shows that too.

Run:  python examples/synthetic/simple_method.py
No optional extras are needed.
"""

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data

SENSITIVE = ["full_name", "email", "phone", "ssn", "patient_code", "age"]


def make_patients(rows: int = 200) -> pd.DataFrame:
    """Build an invented patient list."""
    rng = np.random.default_rng(7)
    age = rng.integers(20, 90, rows)
    return pd.DataFrame(
        {
            "full_name": [f"Testperson Number{i}" for i in range(rows)],
            "email": [f"testperson{i}@example.com" for i in range(rows)],
            "phone": [f"555-01{i % 100:02d}" for i in range(rows)],
            "ssn": [f"000-00-{i:04d}" for i in range(rows)],  # 000 is never issued
            "patient_code": [f"CLINIC-{i:05d}" for i in range(rows)],
            "age": age,
            "department": rng.choice(
                ["cardiology", "dermatology", "neurology"], rows, p=[0.5, 0.3, 0.2]
            ),
            # Older patients come more often, so the two columns are correlated
            "visits_per_year": (age / 5 + rng.normal(0, 2, rows)).round(1),
            "note": [f"Note {i}: prefers morning visits" for i in range(rows)],
        }
    )


def copied_share(real: pd.Series, synthetic: pd.Series) -> float:
    """Share of synthetic values that also occur in the real column."""
    return float(synthetic.isin(real).mean())


def main() -> None:
    real = make_patients()

    # "note" is left out on purpose, to show what happens to a forgotten column
    synthetic = generate_synthetic_data(
        real, num_samples=300, method="simple", sensitive_columns=SENSITIVE, seed=42
    )

    print("Synthetic patients (first 3 rows):")
    print(synthetic.head(3).T.to_string(header=False))
    assert list(synthetic.columns) == list(real.columns)
    assert len(synthetic) == 300

    print("\nShare of synthetic values that are copies of real ones:")
    for col in ["full_name", "email", "phone", "ssn", "patient_code", "note"]:
        share = copied_share(real[col], synthetic[col])
        print(f"  {col:<13}{share:>5.0%}")
        if col in SENSITIVE:
            assert share == 0, f"real values of {col} leaked"
    assert copied_share(real["note"], synthetic["note"]) == 1
    print("  -> 'note' was not listed as sensitive, so real notes were copied!")

    # The fix is to list the column, or to drop it before generating anything
    safer = generate_synthetic_data(
        real,
        num_samples=300,
        method="simple",
        sensitive_columns=SENSITIVE + ["note"],
        seed=42,
    )
    print(f"  note, once listed: {copied_share(real['note'], safer['note']):.0%}")
    assert copied_share(real["note"], safer["note"]) == 0

    print("\nDepartment shares (kept, real vs synthetic):")
    shares = pd.DataFrame(
        {
            "real": real["department"].value_counts(normalize=True),
            "synthetic": synthetic["department"].value_counts(normalize=True),
        }
    )
    print(shares.round(2).to_string())
    assert (shares["real"] - shares["synthetic"]).abs().max() < 0.1

    real_corr = real["age"].corr(real["visits_per_year"])
    synthetic_corr = synthetic["age"].corr(synthetic["visits_per_year"])
    print("\nCorrelation of age and visits (lost, columns are generated separately):")
    print(f"  real {real_corr:.2f}, synthetic {synthetic_corr:.2f}")
    assert real_corr > 0.8 and abs(synthetic_corr) < 0.3

    # The same seed gives the same table, fake names included
    again = generate_synthetic_data(
        real, num_samples=300, method="simple", sensitive_columns=SENSITIVE, seed=42
    )
    pd.testing.assert_frame_equal(synthetic, again)
    print("\nSame seed, same table: yes")

    print(
        "\nGood for demos and tests. It is not proof of anonymity: ranges, averages and"
        "\ncategory shares still come from the real data, and unlisted text is copied."
        "\nThe invented phone numbers and SSNs are random but look valid, so some may belong"
        "\nto a real person: never call them or send them to another system."
    )


if __name__ == "__main__":
    main()
