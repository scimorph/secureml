"""
Replace card and account numbers by other numbers of the same format.

A test team needs payment records that fit the existing database: the card number column
only accepts 16 digits. strategy="fpe" replaces digits by digits, controlled by a secret key.
Shows a key that the program passes itself (master_key), a key from the key manager
(master_key_name), and the limits: it is not a standardized cipher, it cannot be decrypted,
and two short numbers can get the same replacement.

Run:  python examples/anonymization/format_preserving_encryption.py
"""

import hashlib
import os
import secrets
from unittest import mock

import pandas as pd

from secureml import anonymize

FORMATS = {
    "card": r"\d{4} \d{4} \d{4} \d{4}",
    "account": r"\d{16}",
    "member_number": r"\d{8}",
}


def make_payments(n=200):
    """Invented numbers: no real card number starts with 0000."""
    return pd.DataFrame({
        "card": [f"0000 1234 0000 {i:04d}" for i in range(n)],
        "account": [f"99{i * 7919:014d}" for i in range(n)],
        # Text, not integers: a leading zero belongs to the number
        "member_number": [f"{i * 104729 % 10**8:08d}" for i in range(n)],
        "amount": [round(5 + i * 0.37, 2) for i in range(n)],
    })


def replace_numbers(data, columns, **key):
    return anonymize(data, method="pseudonymization", strategy="fpe", sensitive_columns=columns, **key)


def main():
    payments = make_payments()
    columns = list(FORMATS)

    # 1. Pass the key yourself. A hexadecimal secret has to be converted to bytes: a string
    # would be used as text, which is another key than the key manager makes of it (step 2).
    # Create a real key with secrets.token_hex(32). This one is fixed so that every run of the
    # example gives the same numbers.
    secret = hashlib.sha256(b"example only").hexdigest()
    replaced = replace_numbers(payments, columns, master_key=bytes.fromhex(secret))
    print("Original:")
    print(payments.head(3).to_string(index=False))
    print("\nReplaced:")
    print(replaced.head(3).to_string(index=False))
    for column, pattern in FORMATS.items():
        assert replaced[column].str.fullmatch(pattern).all(), column  # Digits stay digits
        assert not replaced[column].isin(payments[column]).any(), column
        assert replaced[column].is_unique, column
    assert replaced["amount"].equals(payments["amount"])

    # 2. Let the key manager find the key, so that it never appears in the code. It looks in
    # HashiCorp Vault if configured, and in the variable SECUREML_<NAME> otherwise. Here the
    # script sets that variable itself, only to be able to run without any preparation.
    with mock.patch.dict(os.environ, {"SECUREML_PAYMENTS_KEY": secret}):
        managed = replace_numbers(payments, columns, master_key_name="payments_key")
    print("\nKey manager and master_key give the same numbers:", managed.equals(replaced))
    assert managed.equals(replaced)

    # The same key gives the same replacement, so tables can still be joined.
    # Another key gives other numbers.
    other = replace_numbers(payments, columns, master_key=secrets.token_bytes(32))
    unchanged = (other["card"] == replaced["card"]).sum()
    print("Card numbers that stay the same with another key:", unchanged)
    assert unchanged == 0

    # Without a key there is an error, not a weak default
    with mock.patch.dict(os.environ):
        for name in [name for name in os.environ if name.startswith("SECUREML_")]:
            del os.environ[name]
        try:
            replace_numbers(payments, columns, master_key_name="unknown_key")
        except ValueError as error:
            print("Unknown key:", error)
        else:
            raise AssertionError("a missing key must be an error")

    # 3. The replacement is not one-to-one. There are only 10,000 numbers of 4 digits, so
    # different originals get the same one. Do not use it for short keys that must be unique.
    short = pd.DataFrame({"branch": [f"{i:04d}" for i in range(2000)]})
    short_replaced = replace_numbers(short, ["branch"], master_key=bytes.fromhex(secret))
    lost = len(short) - short_replaced["branch"].nunique()
    print(f"\n2000 different 4-digit codes became {len(short) - lost} different codes")
    assert short_replaced["branch"].str.fullmatch(r"\d{4}").all() and lost > 0

    # 4. Codes with letters and separators do not keep their format
    code = replace_numbers(pd.DataFrame({"code": ["AB-1234"]}), ["code"], master_key=bytes.fromhex(secret))
    print(f"The code AB-1234 became {code['code'][0]}: the hyphen is gone")
    assert len(code["code"][0]) == 6 and code["code"][0].isalnum()

    print("\nLimits: nobody can turn the new numbers back into the old ones, not even with the key.")
    print("Whoever has the key can still test which card belongs to a record. So this is")
    print("pseudonymized data, not anonymous data. The method is SecureML's own construction. If a")
    print("rule such as PCI DSS asks for a standard algorithm, use an audited product instead.")


if __name__ == "__main__":
    main()
