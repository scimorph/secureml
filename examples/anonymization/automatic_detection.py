"""What happens if you leave out sensitive_columns, and how to check the automatic choice.

Without sensitive_columns, anonymize() picks the columns itself: first by words in the column name,
then by content that looks like e-mail addresses, phone numbers or names. It is a quick way to
find candidates, not a guarantee. The example runs it on the bookings of an invented hotel, lists the
mistakes in both directions, and searches the result for personal data that was overlooked.

Run it from any folder:

    python examples/anonymization/automatic_detection.py
"""

import re

import numpy as np
import pandas as pd

from secureml import anonymize

# Not part of the public API, but it shows the choice before any data is changed
from secureml.anonymization import _identify_sensitive_columns

# What a person who knows the table would list
REALLY_SENSITIVE = {"guest_name", "email", "reach_at", "booked_by", "emergency", "wishes"}


def make_bookings(rows=200, seed=4):
    rng = np.random.default_rng(seed)
    clerks = ["Nora Example", "Otto Sample", "Pia Mockup"]
    return pd.DataFrame(
        {
            # Found by name
            "guest_name": [f"Guest Number{i}" for i in range(rows)],
            "email": [f"guest{i}@example.com" for i in range(rows)],
            # Found by content: few different values that look like names or phone numbers
            "booked_by": rng.choice(clerks, rows),
            "emergency": rng.choice(["555-555-0101", "555-555-0102", "none"], rows),
            # Personal, but every value is different, and such columns are not examined
            "reach_at": [f"family{i}@example.org" for i in range(rows)],
            "wishes": [f"Room {i}, call 555-555-01{i % 100:02d}" if i % 4 == 0 else f"Room {i}" for i in range(rows)],
            # Harmless, but the names contain 'age', 'id' and 'ip'
            "package": rng.choice(["basic", "plus"], rows),
            "prepaid": rng.choice(["yes", "no"], rows),
            "description": rng.choice(["sea view", "garden view"], rows),
            "nights": rng.integers(1, 9, rows),
        }
    )


def find_leftovers(table):
    """Count values per text column that contain an e-mail address or a phone number."""
    pattern = re.compile(r"[\w.+-]+@[\w-]+\.\w+|\d{3}-\d{3}-\d{4}")
    counts = {
        col: int(table[col].astype(str).str.contains(pattern).sum())
        for col in table
        if not pd.api.types.is_numeric_dtype(table[col])
    }
    return {col: count for col, count in counts.items() if count}


def main():
    bookings = make_bookings()
    np.random.seed(0)  # The content check looks at a random sample

    detected = set(_identify_sensitive_columns(bookings))
    print("1. The automatic choice")
    for label, columns in (
        ("correct", detected & REALLY_SENSITIVE),
        ("harmless, but chosen", detected - REALLY_SENSITIVE),
        ("sensitive, but missed", REALLY_SENSITIVE - detected),
    ):
        print(f"  {label}: {', '.join(sorted(columns))}")
    assert detected & REALLY_SENSITIVE == {"guest_name", "email", "booked_by", "emergency"}
    assert detected - REALLY_SENSITIVE == {"package", "prepaid", "description"}

    print("\n2. Masking without sensitive_columns")
    options = {"method": "data-masking", "default_strategy": "redact", "preserve_format": False}
    automatic = anonymize(bookings, **options)
    changed = {col for col in bookings if not automatic[col].equals(bookings[col])}
    print(f"  changed columns: {', '.join(sorted(changed))}")
    assert changed == detected
    leftovers = find_leftovers(automatic)
    print(f"  addresses and phone numbers that are still there: {leftovers}")
    assert set(leftovers) == {"reach_at", "wishes"}

    print("\n3. The same with a list that somebody checked")
    checked = anonymize(bookings, sensitive_columns=sorted(REALLY_SENSITIVE), **options)
    print(f"  addresses and phone numbers that are still there: {find_leftovers(checked) or 'none'}")
    assert not find_leftovers(checked)
    # The harmless columns keep their use
    assert checked["package"].equals(bookings["package"])

    print("\n4. Do not rely on the detection for k-anonymity")
    # For this method, sensitive columns are those to KEEP, such as a diagnosis. The detected
    # names and addresses are therefore released as they are, while the other columns are generalized.
    released = anonymize(bookings, method="k-anonymity", k=5)
    kept = [col for col in ("guest_name", "email") if released[col].isin(bookings[col]).all()]
    print(f"  columns with real values after k-anonymity: {', '.join(kept) or 'none'}")
    # Say which columns identify people, and remove those that do so on their own
    by_hand = anonymize(
        bookings.drop(columns=sorted(REALLY_SENSITIVE)),
        method="k-anonymity",
        k=5,
        sensitive_columns=["prepaid"],
        quasi_identifier_columns=["package", "description", "nights"],
    )
    smallest = by_hand.groupby(["package", "description", "nights"]).size().min()
    print(f"  with columns chosen by hand: groups of at least {smallest}, no names or addresses")
    assert smallest >= 5 and not find_leftovers(by_hand)

    print("\n5. A table in which nothing is detected gives an error instead of an unchanged table")
    try:
        anonymize(bookings[["nights", "reach_at"]], **options)
    except ValueError as error:
        print(f"  {error}")
    else:
        raise AssertionError("expected an error")

    print("\nA search like in step 2 only finds what it searches for. Read some rows of every text column too.")


if __name__ == "__main__":
    main()
