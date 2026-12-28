"""
Mask the columns of a customer table for the screens of a support team.

Support staff should recognize a record without seeing all of it. Shows each masking strategy
of method="data-masking" and its options: character, fixed, regex, random, redact, nullify,
the built-in rules for well-known column names, and the traps to check for.

Run:  python examples/anonymization/data_masking.py
"""

import numpy as np
import pandas as pd

from secureml import anonymize


def make_customers(n=200, seed=4):
    rng = np.random.default_rng(seed)
    first = rng.choice(["Ann", "Bo", "Carla", "Dmitri"], n)
    return pd.DataFrame({
        "name": [f"{name} Example" for name in first],
        "email": [f"{name.lower()}{i:03d}@example.com" for i, name in enumerate(first)],
        "ssn": [f"000-{i % 90 + 10}-{i + 1000}" for i in range(n)],
        "phone": [f"555-555-{i:04d}" for i in range(n)],
        "card": [f"0000 0000 0000 {i + 1000}" for i in range(n)],
        "voucher": [f"GIFT-{i + 1000}" for i in range(n)],
        "income": rng.normal(42000, 9000, n).round().astype(int),
        "balance": rng.normal(500, 150, n).round(2),
        "last_visit": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
        "note": [f"Called about order {i}" for i in range(n)],
    })


def mask(data, rules=None, **options):
    columns = list(rules or data.columns)
    return anonymize(data, method="data-masking", sensitive_columns=columns, masking_rules=rules, **options)


def show(before, after):
    for column in after.columns:
        print(f"  {column:<11}{str(before[column].iloc[0]):<26}-> {after[column].iloc[0]}")


def main():
    customers = make_customers()

    print("1. Without rules: built-in rules for email, ssn and zip_code")
    contacts = customers[["email", "ssn", "voucher"]]
    masked = mask(contacts)
    show(contacts, masked)
    assert masked["email"].str.fullmatch(r"[a-z]\*\*\*@example\.com").all()
    assert masked["ssn"].str.fullmatch(r"\*\*\*-\d\d-\*\*\*\*").all()
    # Every other column gets the default strategy: "character" with 2 visible characters at
    # each end. preserve_format=False applies the default strategy to all columns.
    masked = mask(contacts, default_strategy="redact", preserve_format=False)
    assert (masked == "[REDACTED]").all().all()

    print("\n2. Text: one rule per column")
    rules = {
        # Set show_first and show_last both: each one is 2 if left out
        "card": {"strategy": "character", "show_first": 0, "show_last": 4, "mask_char": "#"},
        # Always the same text, so not even the length of the value is visible
        "phone": {"strategy": "fixed", "format": "XXX-XXX-XXXX", "mask_char": "X"},
        "name": {"strategy": "regex", "pattern": r"^(\w)\w* (\w)\w*$", "replacement": r"\1. \2."},
        # Random letters for letters and digits for digits; other characters stay
        "voucher": {"strategy": "random", "preserve_length": True},
        "note": {"strategy": "redact", "redaction_text": "[removed]"},
        "ssn": {"strategy": "nullify"},
    }
    text = customers[list(rules)]
    masked = mask(text, rules)
    show(text, masked)
    assert masked["card"].str.fullmatch(r"#{15}\d{4}").all()
    assert set(masked["phone"]) == {"XXX-XXX-XXXX"} and set(masked["note"]) == {"[removed]"}
    assert masked["name"].str.fullmatch(r"[A-D]\. E\.").all()
    assert masked["voucher"].str.fullmatch(r"[A-Z]{4}-\d{4}").all()
    assert masked["ssn"].isna().all()

    print("\n3. Numbers and dates")
    rules = {
        # New numbers with about the same mean and spread, within the real minimum and maximum
        "income": {"strategy": "random", "preserve_statistics": True},
        # A random number with the same number of digits before the decimal point
        "balance": {"strategy": "random"},
        # A random date, at most 5 calendar years earlier or later
        "last_visit": {"strategy": "random"},
    }
    figures = customers[list(rules)]
    np.random.seed(0)  # preserve_statistics uses NumPy's global random generator
    masked = mask(figures, rules)
    show(figures, masked)
    income, new_income = customers["income"], masked["income"]
    print(f"  income mean {income.mean():.0f} -> {new_income.mean():.0f}, std {income.std():.0f} -> {new_income.std():.0f}")
    link = new_income.corr(income)
    print(f"  correlation between real and masked income: {link:.2f}")
    assert abs(new_income.mean() - income.mean()) < 0.1 * income.mean()
    assert abs(new_income.std() - income.std()) < 0.2 * income.std()
    assert new_income.between(income.min(), income.max()).all() and abs(link) < 0.25
    digits = [frame["balance"].abs().astype(int).astype(str).str.len() for frame in (figures, masked)]
    assert digits[0].equals(digits[1])
    assert (masked["last_visit"].dt.year - 2024).abs().max() <= 5

    print("\n4. Traps")
    # Rules apply to every value alike. Check short and unusual values yourself.
    odd = pd.DataFrame({"name": ["Bo", "Bernadette"], "phone": ["555-555-0100", "ask Ann, room 12"]})
    rules = {
        "name": {"strategy": "character", "show_first": 1, "show_last": 1},
        "phone": {"strategy": "regex", "pattern": r"\d{3}-\d{3}-(\d{4})", "replacement": r"***-***-\1"},
    }
    masked = mask(odd, rules)
    show(odd.iloc[::-1], masked.iloc[::-1])
    print(f"  too short to mask, so unchanged:       {masked['name'][0]}")
    print(f"  no match with your regex, so unchanged: {masked['phone'][1]}")
    unmasked = [column for column in odd if (masked[column] == odd[column]).any()]
    assert unmasked == ["name", "phone"]

    # Random masking with a seed (the default) gives equal values equal masks, so frequent
    # values can be recognized by counting. seed=None draws a new mask for every row.
    plan = pd.DataFrame({"plan": ["basic"] * 90 + ["gold"] * 10})
    seeded = mask(plan, {"plan": {"strategy": "random"}})["plan"]
    unseeded = mask(plan, {"plan": {"strategy": "random", "seed": None}})["plan"]
    print(f"  different masks for 2 different values: {seeded.nunique()} with a seed, {unseeded.nunique()} without")
    assert seeded.nunique() == 2 and unseeded.nunique() > 50

    print("\nMasking hides values on a screen. It does not make a table anonymous: visible parts,")
    print("value lengths and unmasked columns can together still identify a person.")


if __name__ == "__main__":
    main()
