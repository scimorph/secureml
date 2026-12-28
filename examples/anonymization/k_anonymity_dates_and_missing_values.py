"""k-anonymity on hospital data with dates, time zones, missing values and category columns.

Dates identify people very well: a birth date with a postal code is often enough. This example
shows what k-anonymity does with the kinds of columns that real tables have:

- dates become months, years or decades, also when they have a time zone
- a missing value counts as a value: it can be just as rare, and therefore as revealing, as others
- categories with fewer than k rows become "[GENERALIZED]", and are suppressed if that is not enough

Run it from any folder:

    python examples/anonymization/k_anonymity_dates_and_missing_values.py
"""

from collections import Counter

import numpy as np
import pandas as pd

from secureml import anonymize

K = 5
MARKERS = {"[SUPPRESSED]", "[GENERALIZED]", "[UNKNOWN]"}


def make_admissions(n=3000, seed=11):
    """Invent a table of hospital admissions, one row per patient."""
    rng = np.random.default_rng(seed)
    birth_date = pd.Timestamp("1940-01-01") + pd.to_timedelta(rng.integers(0, 60 * 365, n), unit="D")
    admitted = pd.Timestamp("2022-01-01", tz="UTC") + pd.to_timedelta(rng.integers(0, 3 * 365 * 24, n), unit="h")
    ward = rng.choice(["Cardiology", "Surgery", "Oncology"], n, p=[0.5, 0.3, 0.2])
    ward[[10, 500, 2000]] = "Burns"  # Only three patients
    return pd.DataFrame(
        {
            # 3% of the birth dates and 10% of the visit counts are unknown
            "birth_date": pd.Series(birth_date).where(rng.random(n) > 0.03),
            "admitted": admitted,
            "ward": pd.Categorical(ward),
            "earlier_visits": pd.array(np.where(rng.random(n) < 0.1, None, rng.integers(0, 4, n)), dtype="Int64"),
            "days_in_hospital": rng.integers(1, 15, n),
        }
    )


def group_sizes(table, columns):
    """Count combinations in plain Python. pandas' groupby would leave out missing values by default."""
    rows = table[columns].astype(object).to_numpy()
    return Counter(tuple("missing" if pd.isna(value) else str(value) for value in row) for row in rows)


def main():
    admissions = make_admissions()
    # The time zone decides which day, month or year a moment belongs to. Convert to local time
    # first if that is what other people know about the admission.
    admissions["admitted"] = admissions["admitted"].dt.tz_convert("Etc/GMT-2")  # Two hours ahead of UTC

    released = anonymize(admissions, method="k-anonymity", k=K, sensitive_columns=["days_in_hospital"])
    quasi_identifiers = ["birth_date", "admitted", "ward", "earlier_visits"]

    print("Original rows:")
    print(admissions.head(6).to_string())
    print("\nReleased rows:")
    print(released.head(6).to_string())

    print("\nValues per column, original -> released:")
    for col in quasi_identifiers:
        kept = released.loc[released[col].ne("[SUPPRESSED]").fillna(True), col]
        values = sorted({"missing" if pd.isna(value) else str(value) for value in kept})
        print(f"  {col} ({admissions[col].dtype}): {admissions[col].nunique()} -> {len(values)}: {', '.join(values)}")

    suppressed = int(released["ward"].eq("[SUPPRESSED]").sum())
    sizes = group_sizes(released, quasi_identifiers)
    print(f"\nSuppressed rows: {suppressed} of {len(released)}, removed rows: {len(admissions) - len(released)}")
    print(f"Smallest group: {min(sizes.values())} patients (k = {K})")
    assert min(sizes.values()) >= K

    # Unknown birth dates got a marker, and people with that marker form groups of at least k too
    unknown = released[released["birth_date"].eq("[UNKNOWN]")]
    print(f"\nPatients without a birth date: {admissions['birth_date'].isna().sum()}, still marked so: {len(unknown)}")
    print("The others among them were suppressed or removed, because too few shared their other values.")
    assert admissions.loc[unknown.index, "birth_date"].isna().all()
    assert len(unknown) > 0 and min(group_sizes(unknown, quasi_identifiers).values()) >= K

    # No released birth date may be more precise than a year
    labels = {value for value in released["birth_date"] if value not in MARKERS}
    assert labels and all(len(label) <= 5 for label in labels), labels

    # The ward with fewer than k patients must not appear
    burns = int(admissions["ward"].eq("Burns").sum())
    print(f"Patients in the Burns ward: {burns}, rows that still say Burns: {released['ward'].eq('Burns').sum()}")
    assert 0 < burns < K and not released["ward"].eq("Burns").any()

    print("\nDates stored as text are not recognized as dates. They would be treated as categories,")
    print("so nearly all of them would be lost. Convert them with pd.to_datetime first:")
    as_text = admissions.assign(birth_date=admissions["birth_date"].dt.strftime("%Y-%m-%d"))
    text_result = anonymize(as_text, method="k-anonymity", k=K, sensitive_columns=["days_in_hospital"])
    print(f"  released birth dates: {text_result['birth_date'].value_counts().head(3).to_dict()}")
    assert min(group_sizes(text_result, quasi_identifiers).values()) >= K


if __name__ == "__main__":
    main()
