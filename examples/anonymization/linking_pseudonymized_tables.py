"""
Link two tables after replacing the personal key that they share.

A pharmacy chain and its delivery service both know customers by e-mail address. An analyst
needs to combine the two tables, but not the addresses. If both tables are pseudonymized with
the same secret salt, equal addresses get equal pseudonyms and the join still works. With
another salt the pseudonyms do not match, so the tables of two projects cannot be linked.

Run:  python examples/anonymization/linking_pseudonymized_tables.py
"""

import hashlib
import secrets

import numpy as np
import pandas as pd

from secureml import anonymize


def make_tables(seed=11):
    """Invent 900 orders from 300 customers, and the delivery records of 240 of them."""
    rng = np.random.default_rng(seed)
    emails = np.array([f"customer{i:03d}@example.com" for i in range(300)])
    orders = pd.DataFrame({
        "email": rng.choice(emails, 900),
        "amount": rng.gamma(2.0, 15.0, 900).round(2),
    })
    deliveries = pd.DataFrame({
        # The delivery service stores addresses differently: capital letters and a space
        "email": [f"{email.capitalize()} " for email in rng.permutation(emails)[:240]],
        "late_deliveries": rng.poisson(0.7, 240),
    })
    return orders, deliveries


def normalize(emails):
    """Even one different character gives another pseudonym, so agree on one spelling first."""
    return emails.str.strip().str.lower()


def pseudonymize_key(table, salt):
    result = anonymize(
        table,
        method="pseudonymization",
        sensitive_columns=["email"],
        strategy="deterministic",
        salt=salt,
        # The default (True) keeps the domain and cuts the pseudonym to the length of the
        # part before the @. Short pseudonyms can be equal for different people, which would
        # join the wrong rows.
        preserve_format=False,
    )
    return result.rename(columns={"email": "customer"})


def matched(left, right):
    """Number of different customers that occur in both tables."""
    return len(set(left["customer"]) & set(right["customer"]))


def main():
    orders, deliveries = make_tables()

    # The salt is a secret, like a password: generate it once, keep it in a key store (see
    # examples/keys), and never deliver it together with the data.
    project_salt = secrets.token_hex(32)

    # 1. Without a common spelling nothing matches, although the customers are the same
    unprepared = matched(pseudonymize_key(orders, project_salt), pseudonymize_key(deliveries, project_salt))
    orders["email"] = normalize(orders["email"])
    deliveries["email"] = normalize(deliveries["email"])
    in_both = len(set(orders["email"]) & set(deliveries["email"]))

    # 2. Same salt: the join gives exactly the result that the real addresses would give
    safe_orders = pseudonymize_key(orders, project_salt)
    safe_deliveries = pseudonymize_key(deliveries, project_salt)
    linked = safe_orders.merge(safe_deliveries, on="customer")
    expected = orders.merge(deliveries, on="email")

    print("Customers in both tables:             ", in_both)
    print("  found before normalizing the key:   ", unprepared)
    print("  found with the same salt:           ", matched(safe_orders, safe_deliveries))
    assert unprepared == 0 and matched(safe_orders, safe_deliveries) == in_both > 200
    assert safe_orders["customer"].nunique() == orders["email"].nunique()  # No two people merged
    pd.testing.assert_frame_equal(linked.drop(columns="customer"), expected.drop(columns="email"))

    # 3. Another project uses another salt, so its table cannot be joined with ours by this key
    other_project = pseudonymize_key(deliveries, secrets.token_hex(32))
    print("  found with a different salt:        ", matched(safe_orders, other_project))
    assert matched(safe_orders, other_project) == 0

    print("\nLinked table:")
    print(linked.head(3).to_string(index=False))
    spending = linked.groupby("late_deliveries")["amount"].agg(["mean", "size"]).round(2)
    print("\nAverage order by number of late deliveries:")
    print(spending.to_string())
    assert not linked.astype(str).apply(lambda column: column.str.contains("@")).any().any()

    # 4. Why the salt matters: anybody can hash a list of known addresses
    guesses = {hashlib.sha256(email.encode()).hexdigest()[:32] for email in orders["email"].unique()}
    unsalted = anonymize(
        orders, method="pseudonymization", sensitive_columns=["email"], strategy="hash", preserve_format=False
    )
    found_unsalted = unsalted["email"].isin(guesses).mean()
    found_salted = safe_orders["customer"].isin(guesses).mean()
    print("\nOrders identified by hashing a list of known addresses:")
    print(f"  without a salt {found_unsalted:.0%}, with a secret salt {found_salted:.0%}")
    assert found_unsalted == 1 and found_salted == 0

    print("\nThe tables are pseudonymized, not anonymous. Whoever has the salt can identify every")
    print("customer, and all orders of a person stay together, so a known purchase can give")
    print("somebody away. Under GDPR this is still personal data.")


if __name__ == "__main__":
    main()
