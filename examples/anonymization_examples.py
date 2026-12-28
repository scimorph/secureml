"""The four anonymization methods of SecureML on one small table of invented people.

1. k-anonymity: make values coarser until every combination of them is shared by k people
2. pseudonymization: replace identifiers by codes (hash, salted hash, keyed)
3. data masking: hide all or part of a value
4. generalization: replace values by broader ones with rules of your own

Only the first one gives a measurable guarantee. The others make data less revealing, but the
result is still personal data. See examples/anonymization/ for a closer look at each method.

Run it from any folder:

    python examples/anonymization_examples.py
"""

import numpy as np
import pandas as pd

from secureml import anonymize
from secureml.anonymization import _identify_sensitive_columns

DATA = [
    {'id': 1, 'name': 'Alice Smith', 'age': 30, 'zipcode': '12345', 'diagnosis': 'Flu', 'email': 'alice.s@example.com', 'income': 60000, 'phone': '555-0134'},
    {'id': 2, 'name': 'Bob Johnson', 'age': 45, 'zipcode': '12345', 'diagnosis': 'Diabetes', 'email': 'b.johnson@example.net', 'income': 85000, 'phone': '555-0178'},
    {'id': 3, 'name': 'Charlie Green', 'age': 30, 'zipcode': '67890', 'diagnosis': 'Allergy', 'email': 'charlie@example.org', 'income': 55000, 'phone': '555-0122'},
    {'id': 4, 'name': 'Diana Price', 'age': 35, 'zipcode': '12345', 'diagnosis': 'Flu', 'email': 'diana.p@example.com', 'income': 72000, 'phone': '555-0144'},
    {'id': 5, 'name': 'Ethan Moore', 'age': 50, 'zipcode': '98765', 'diagnosis': 'Hypertension', 'email': 'ethan.m@example.net', 'income': 120000, 'phone': '555-0100'},
    {'id': 6, 'name': 'Alice Miller', 'age': 30, 'zipcode': '12345', 'diagnosis': 'Cold', 'email': 'alice.m@example.com', 'income': 61000, 'phone': '555-0135'},
    {'id': 7, 'name': 'Bob Davis', 'age': 45, 'zipcode': '12345', 'diagnosis': 'Diabetes', 'email': 'b.davis@example.net', 'income': 86000, 'phone': '555-0179'},
    {'id': 8, 'name': 'Frank Stone', 'age': 40, 'zipcode': '67890', 'diagnosis': 'Headache', 'email': 'frank@example.org', 'income': 70000, 'phone': '555-0123'},
    {'id': 9, 'name': 'Grace Harper', 'age': 35, 'zipcode': '12345', 'diagnosis': 'Cold', 'email': 'grace.h@example.com', 'income': 75000, 'phone': '555-0145'},
    {'id': 10, 'name': 'Henry Jones', 'age': 50, 'zipcode': '98765', 'diagnosis': 'Hypertension', 'email': 'henry.j@example.net', 'income': 125000, 'phone': '555-0101'},
]


def show(title, table):
    print(f"\n{title}:")
    print(table.to_string(index=False))


def k_anonymity_example(df):
    print("\n" + "=" * 50)
    print("Example 1: k-Anonymity (k=2)")

    # Without sensitive_columns, anonymize() uses this detection, which mostly looks at column names.
    # Here it selects every column, which would leave k-anonymity nothing to generalize,
    # so the columns are given explicitly below.
    print(f"Automatically identified sensitive columns: {_identify_sensitive_columns(df)}")

    # Sensitive columns are kept as they are; quasi-identifiers are generalized. The id is left
    # out completely: it points to one person, so publishing it would defeat the purpose.
    sensitive = ['diagnosis', 'income']
    quasi_identifiers = ['age', 'zipcode', 'name', 'email', 'phone']
    result = anonymize(
        df.drop(columns='id'),
        method="k-anonymity",
        k=2,
        sensitive_columns=sensitive,
        quasi_identifier_columns=quasi_identifiers,
        suppression_threshold=0.2,  # Accept 20% suppressed rows instead of coarser values
    )
    show("Anonymized with k-Anonymity (k=2)", result)
    sizes = result.groupby(quasi_identifiers).size()
    print(f"Smallest group: {sizes.min()} people")
    assert sizes.min() >= 2
    # k-anonymity does not hide what a whole group has in common
    print("Note: both people of age 45 have diabetes, so anyone who knows a 45-year-old in this")
    print("table learns their diagnosis, although nobody can tell which of the two rows is theirs.")


def pseudonymization_example(df):
    print("\n" + "=" * 50)
    print("Example 2: Pseudonymization")
    sensitive = ['name', 'email', 'phone']

    # Strategy: hash. There is no secret, so anyone can hash a list of known phone numbers and
    # compare. preserve_format keeps the domain of emails and turns names into initials,
    # which are not unique: do not use pseudonymized names to tell people apart.
    hashed = anonymize(
        df, method="pseudonymization", sensitive_columns=sensitive, strategy="hash", preserve_format=True
    )
    show("Pseudonymized with an unsalted hash", hashed)

    # Strategy: deterministic. The same as hash with a salt, which has to stay secret
    salted = anonymize(
        df,
        method="pseudonymization",
        sensitive_columns=sensitive,
        strategy="deterministic",
        salt="demo-salt-replace-me",
    )
    show("Pseudonymized with a salted hash", salted)

    # Strategy: fpe, a simplified format-preserving scheme that needs a key. Without master_key it loads
    # the key "fpe_master_key" (or master_key_name) with the key manager, e.g. from Vault.
    # Use it as one-way pseudonymization: the library cannot decrypt the result. Only values made of digits
    # alone stay digits; "555-0134" loses its dash and becomes letters and digits.
    keyed = anonymize(
        df, method="pseudonymization", sensitive_columns=sensitive, strategy="fpe", master_key="demo-key-replace-me"
    )
    show("Pseudonymized with FPE", keyed)

    for result in (hashed, salted, keyed):
        assert not set(result['phone']) & set(df['phone'])
        assert result['phone'].is_unique
    assert not set(hashed['phone']) & set(salted['phone'])


def masking_example(df):
    print("\n" + "=" * 50)
    print("Example 3: Data Masking")
    masking_rules = {
        # Mask the local part of the address
        "email": {"strategy": "regex", "pattern": r"(.*)(@.*)", "replacement": r"masked***\2"},
        # Show the last 4 digits. Set both ends: the default is to show 2 characters at each end
        "phone": {"strategy": "character", "show_first": 0, "show_last": 4, "mask_char": "X"},
        # The same text for everybody
        "income": {"strategy": "fixed", "format": "******"},
        # Initial and dots. The number of dots still reveals the length of the name
        "name": {"strategy": "character", "show_first": 1, "show_last": 0, "mask_char": "."},
    }
    masked = anonymize(df, method="data-masking", sensitive_columns=list(masking_rules), masking_rules=masking_rules)
    show("Masked with custom rules", masked)
    assert masked['phone'].str.startswith("XXXX").all()
    assert masked['income'].eq("******").all()

    # Random numbers from a normal distribution with the mean and standard deviation of the column, clipped
    # to its range. They are drawn with NumPy's global generator. With 10 rows the result can be far off.
    np.random.seed(0)
    noisy = anonymize(
        df,
        method="data-masking",
        sensitive_columns=['income'],
        masking_rules={"income": {"strategy": "random", "preserve_statistics": True}},
    )
    show("Random incomes", noisy[['id', 'income']])
    print(f"Mean income: {df['income'].mean():.0f} -> {noisy['income'].mean():.0f} (only close in larger tables)")
    assert noisy['income'].between(df['income'].min(), df['income'].max()).all()


def generalization_example(df):
    print("\n" + "=" * 50)
    print("Example 4: Generalization")
    diagnosis_groups = {
        "Flu": "Respiratory",
        "Cold": "Respiratory",
        "Allergy": "Immune",
        "Diabetes": "Endocrine",
        "Hypertension": "Cardiovascular",
        "Headache": "Neurological",
    }
    generalization_rules = {
        "age": {"method": "range", "range_size": 10},  # Group age into 10-year bands
        "zipcode": {"method": "topk", "k": 1, "other_value": "Other_Zip"},  # Keep only the most common one
        "diagnosis": {"method": "hierarchy", "taxonomy": diagnosis_groups, "level": 1},
    }
    # Generalization changes only the listed columns, so remove the direct identifiers yourself
    result = anonymize(
        df.drop(columns=['id', 'name', 'email', 'phone']),
        method="generalization",
        sensitive_columns=list(generalization_rules),
        generalization_rules=generalization_rules,
    )
    show("Generalized", result)
    assert set(result['zipcode']) == {"12345", "Other_Zip"}
    assert set(result['diagnosis']) <= set(diagnosis_groups.values())

    # Unlike k-anonymity, these rules promise nothing about the size of the groups
    smallest = result.groupby(['age', 'zipcode']).size().min()
    print(f"Smallest group with the same age and zipcode: {smallest}")


def main():
    df = pd.DataFrame(DATA)
    show("Original data", df)
    k_anonymity_example(df)
    pseudonymization_example(df)
    masking_example(df)
    generalization_example(df)
    print("\nAnonymization examples complete.")


if __name__ == "__main__":
    main()
