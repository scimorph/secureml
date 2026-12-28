"""
Protect a table in layers: pseudonymize, mask, generalize, then k-anonymize.

A sports association gives injury records to a research group. No single method fits all
columns: names are not needed at all, the member number becomes a pseudonym, contact details
are masked, and exact values become ranges. Only the last step, k-anonymity, looks at the
columns together. After each step the script counts the people whose details are unique, and
at the end it searches the release for anything that identifies a person directly.

Run:  python examples/anonymization/layered_pipeline.py
"""

import secrets

import numpy as np
import pandas as pd

from secureml import anonymize

K = 5
# Known to neighbours, colleagues or other databases. The masked e-mail belongs here as well:
# what is left of it, the provider, still tells people apart.
QUASI_IDENTIFIERS = ["age", "postcode", "email", "injured_on"]


def make_records(n=2000, seed=21):
    """Invent one injury record per member."""
    rng = np.random.default_rng(seed)
    first = rng.choice(["Ada", "Ben", "Cleo", "Dan", "Eva", "Finn"], n)
    provider = rng.choice(["mail.example.com", "post.example.com", "smallclub.example.com"], n, p=[0.8, 0.195, 0.005])
    return pd.DataFrame({
        "name": [f"{name} Sample{i:04d}" for i, name in enumerate(first)],
        "member_number": [f"M-{number}" for number in rng.permutation(np.arange(100000, 100000 + n))],
        "email": [f"{name.lower()}{i:04d}@{domain}" for i, (name, domain) in enumerate(zip(first, provider))],
        "phone": [f"555-01{i // 1000}-{i:04d}" for i in range(n)],
        "age": rng.normal(34, 11, n).clip(16, 80).astype(int),
        "postcode": rng.choice(["10", "20", "30"], n) + pd.Series(rng.integers(100, 1000, n)).astype(str),
        "injured_on": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 366, n), unit="D"),
        "injury": rng.choice(["knee", "ankle", "shoulder", "concussion"], n, p=[0.35, 0.35, 0.2, 0.1]),
    })


def report(step, data):
    sizes = data.groupby(QUASI_IDENTIFIERS, dropna=False).size()
    unique = int((sizes == 1).sum())
    print(f"  {step:<28}{unique:>5} people with unique details, smallest group {sizes.min()}")
    return unique


def protect(records):
    print("Steps:")
    counts = [report("original", records)]

    # 0. The best protection for a column that nobody needs is to leave it out
    data = records.drop(columns="name")

    # 1. The member number links to later deliveries, so replace it by a stable pseudonym.
    # Keep the salt in a key store as long as deliveries have to match, then delete it.
    data = anonymize(
        data, method="pseudonymization", sensitive_columns=["member_number"],
        strategy="deterministic", salt=secrets.token_hex(32), preserve_format=False,
    )
    # 2. Keep the e-mail provider and the information that there is a phone number
    data = anonymize(
        data, method="data-masking", sensitive_columns=["email", "phone"],
        masking_rules={
            "email": {"strategy": "regex", "pattern": r"^.*@", "replacement": "***@"},
            "phone": {"strategy": "fixed", "format": "XXX-XXXX-XXXX"},
        },
    )
    counts.append(report("pseudonymized and masked", data))

    # 3. Choose ranges that make sense for the research question
    data = anonymize(
        data, method="generalization", sensitive_columns=["age", "postcode", "injured_on"],
        generalization_rules={
            "age": {"method": "range", "range_size": 10, "min_bound": 0},
            "postcode": {"method": "string", "string_method": "prefix", "length": 2, "replacement": "***"},
            "injured_on": {"method": "date", "level": "quarter"},
        },
    )
    counts.append(report("generalized", data))

    # 4. Rare combinations are still left. k-anonymity merges or suppresses those. It returns
    # sensitive_columns unchanged, so they must not contain anything that identifies.
    data = anonymize(
        data, method="k-anonymity", k=K, sensitive_columns=["injury"], quasi_identifier_columns=QUASI_IDENTIFIERS
    )
    counts.append(report("k-anonymized", data))
    return data, counts


def verify(records, release):
    """Check the release itself instead of trusting the steps."""
    text = release.to_csv(index=False).lower()
    print("\nOriginal values found anywhere in the release:")
    for column in ["name", "member_number", "email", "phone"]:
        found = sum(value.lower() in text for value in records[column])
        print(f"  {column:<15}{found}")
        assert found == 0, column
    for column in ["age", "postcode", "injured_on"]:
        exact = release[column].astype(str).isin(set(records[column].astype(str))).sum()
        print(f"  {column:<15}{exact}")
        assert exact == 0, column

    groups = release.groupby(QUASI_IDENTIFIERS, dropna=False)
    assert groups.size().min() >= K
    assert release["member_number"].is_unique
    return groups


def main():
    records = make_records()
    release, unique = protect(records)
    assert unique[0] > 1900 and unique[1] > 1900  # Removing direct identifiers changes little
    assert unique[1] > unique[2] > unique[3] == 0

    groups = verify(records, release)
    print("\nRelease:")
    print(release.assign(member_number=release["member_number"].str[:8] + "...").head(4).to_string(index=False))

    suppressed = (release["age"] == "[SUPPRESSED]").sum()
    print(f"\nRows: {len(release)} of {len(records)}, details suppressed in {suppressed}")
    before, after = (table["injury"].value_counts(normalize=True) for table in (records, release))
    print(f"Largest change in the share of an injury: {(before - after).abs().max():.1%}")
    assert len(release) > len(records) - K and suppressed < 0.1 * len(records)
    assert (before - after).abs().max() < 0.01

    # k-anonymity does not look at the injuries: a group can agree on them
    certainty = groups["injury"].agg(lambda injuries: injuries.value_counts(normalize=True).max())
    overall = before.max()
    print(f"Most common injury: {overall:.0%} of everybody, but up to {certainty.max():.0%} within one group")
    assert certainty.max() > overall

    print(f"\nWhat is left: the age, area, provider and quarter of a person fit at least {K} rows, but")
    print("whoever knows more, such as the injury, can narrow that down, and in some groups the")
    print("injury is easy to guess. While the salt exists, the association can trace each row back.")
    print("The release is safer, not anonymous.")


if __name__ == "__main__":
    main()
