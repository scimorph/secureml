#!/usr/bin/env python
"""
Example script demonstrating HashiCorp Vault integration with SecureML.

This script shows how to:
1. Configure SecureML to use HashiCorp Vault for key management
2. Generate and store an encryption key
3. Use it to pseudonymize data

It also runs without Vault: it then uses a random key in an environment variable. To try it with
Vault, install the client with "pip install secureml[vault]", start a development server

    vault server -dev -dev-root-token-id=myroot

and set SECUREML_VAULT_URL=http://127.0.0.1:8200 and SECUREML_VAULT_TOKEN=myroot. A development
server keeps everything in memory and does not use TLS: do not store real keys in it.

examples/keys/vault.py shows outages, wrong tokens and key replacement in more detail.
"""

import hashlib
import logging
import os
import secrets
import warnings

import pandas as pd

# Without the Vault client, SecureML warns on import. Step 1 below explains it instead.
warnings.filterwarnings("ignore", message="HashiCorp Vault client")

from secureml import (
    KeyManager,
    anonymize,
    configure_default_key_manager,
    get_encryption_key,
)

# A name of its own: storing a key replaces an existing one of the same name, and data that was
# pseudonymized with the old key could then no longer be linked to new data.
KEY_NAME = "example_fpe_key"
ENVIRONMENT_VARIABLE = f"SECUREML_{KEY_NAME.upper()}"
SENSITIVE_COLUMNS = ["name", "email", "ssn", "credit_card"]


def make_dataset():
    """Invented people. The SSNs and card numbers are not valid."""
    return pd.DataFrame({
        "name": ["Test Person", "Jane Sample", "Bob Example", "Alice Invented"],
        "email": [
            "test.person@example.com",
            "jane.sample@example.com",
            "bob.example@example.com",
            "alice.invented@example.com",
        ],
        "ssn": ["000-45-6789", "000-65-4321", "000-78-9012", "000-54-9876"],
        "credit_card": [
            "0000-1111-2222-3333",
            "0000-5555-5555-4444",
            "0000-8224-6310-0051",
            "0000-1111-1111-1117",
        ],
        "age": [32, 45, 28, 36],
        "income": [75000, 82000, 65000, 95000],
    })


def store_key_in_vault(vault_url, vault_token):
    """Make sure that Vault holds the example key. Return False if Vault cannot be used."""
    if not vault_url or not vault_token:
        print("SECUREML_VAULT_URL and SECUREML_VAULT_TOKEN are not set, so Vault is not used.")
        return False
    key_manager = KeyManager(vault_url=vault_url, vault_token=vault_token, use_env_fallback=False)
    if key_manager.vault_client is None:
        print("No connection to Vault. Check the address, the token and that hvac is installed.")
        return False
    try:
        key_manager.get_encryption_key(KEY_NAME)
        print(f"Vault already has the key {KEY_NAME}. It is used again.")
        return True
    except ValueError:
        pass  # not stored yet
    if key_manager.set_secret(KEY_NAME, secrets.token_hex(32)):
        print(f"Stored a new random key as {KEY_NAME} in Vault")
        return True
    print("Vault refused to store the key. Does the token allow writing below secret/secureml?")
    return False


def main():
    """Run the example."""
    # Problems with Vault are explained below, so do not print the library's log as well
    logging.getLogger("secureml.key_management").setLevel(logging.CRITICAL)

    print("SecureML - HashiCorp Vault Integration Example")
    print("==============================================")
    vault_url = os.environ.get("SECUREML_VAULT_URL")
    vault_token = os.environ.get("SECUREML_VAULT_TOKEN")

    # Step 1: Generate a key and store it in Vault
    print("\n1. Storing a key...")
    in_vault = store_key_in_vault(vault_url, vault_token)
    if not in_vault:
        os.environ[ENVIRONMENT_VARIABLE] = secrets.token_hex(32)
        print(f"Using a random key in the environment variable {ENVIRONMENT_VARIABLE} instead.")
        print("It is lost when this script ends.")

    # Step 2: Configure the key manager that SecureML uses when it needs a key
    print("\n2. Configuring the default key manager...")
    configure_default_key_manager(
        vault_url=vault_url,
        vault_token=vault_token,
        vault_path="secureml",
        # Only fall back if we know that Vault is not used. Otherwise an outage of Vault could
        # silently switch to another key.
        use_env_fallback=not in_vault,
        # True would use a key that is calculated from the public source code of SecureML when no
        # other is found. Anybody could then recompute the pseudonyms.
        use_default_fallback=False,
    )
    print(f"Keys come from {'Vault' if in_vault else 'environment variables'}")

    # Step 3: Create a sample dataset with sensitive information
    print("\n3. Creating sample dataset...")
    df = make_dataset()
    print(df.to_string())

    # Step 4: Use the key for pseudonymization
    print("\n4. Pseudonymizing data with the format-preserving strategy...")
    options = {
        "method": "pseudonymization",
        "strategy": "fpe",
        "sensitive_columns": SENSITIVE_COLUMNS,
        "master_key_name": KEY_NAME,  # the name under which the key was stored
    }
    pseudonymized = anonymize(df, **options)
    print(pseudonymized.to_string())
    for column in SENSITIVE_COLUMNS:
        assert not set(pseudonymized[column]) & set(df[column]), f"{column} still has real values"
    assert pseudonymized[["age", "income"]].equals(df[["age", "income"]])
    assert anonymize(df, **options).equals(pseudonymized), "the same key gives the same pseudonyms"
    print("\nThe same key always gives the same pseudonyms, so tables can still be linked. This data")
    print("is not anonymous: age and income are unchanged, and the pseudonyms keep the format,")
    print("which includes the domain of e-mail addresses and the initials of names. People with the")
    print("same initials get the same value, so link tables by the e-mail address, not by the name.")

    # Step 5: Get the key directly, for example for another library
    print("\n5. Demonstrating direct key access...")
    key = get_encryption_key(key_name=KEY_NAME)
    assert len(key) == 32
    # Never print a key or a part of it. A hash is enough to compare keys.
    print(f"Retrieved a key of {len(key)} bytes, fingerprint {hashlib.sha256(key).hexdigest()[:8]}")
    if in_vault:
        print(f"The key {KEY_NAME} stays in Vault. Delete it there if you do not need it.")


if __name__ == "__main__":
    main()
