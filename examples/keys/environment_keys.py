"""
Read encryption keys from environment variables with KeyManager.

A small billing service keeps its keys in environment variables. The example shows:

* how a key name maps to a variable (``billing_key`` -> ``SECUREML_BILLING_KEY``)
* the three output encodings and different key lengths
* how hex secrets and plain text secrets are treated differently
* the errors for missing, empty and too short secrets

Environment variables are readable by the process, its children and often by
administrators or crash reports. For production, prefer a secret store such as Vault.

Run it with:

    python examples/keys/environment_keys.py

No optional extras are needed.
"""

import base64
import hashlib
import os
import secrets
from unittest import mock

from secureml import KeyManager


def fingerprint(key: bytes) -> str:
    """Identify a key in the output without printing the key itself."""
    return hashlib.sha256(b"fingerprint" + key).hexdigest()[:8]


def show_error(label: str, function, *args, **kwargs) -> str:
    """Call a function that must raise ValueError, and print and return the message."""
    try:
        function(*args, **kwargs)
    except ValueError as error:
        print(f"  {label}: {error}")
        return str(error)
    raise AssertionError(f"{label}: expected a ValueError")


def run() -> None:
    # Normally the deployment sets the variable, not the program. 32 random bytes
    # written as 64 hex characters is the best format for a secret.
    os.environ["SECUREML_BILLING_KEY"] = secrets.token_hex(32)
    manager = KeyManager()  # the environment is used by default, development keys are not

    print("1. Encodings of one key")
    key = manager.get_encryption_key("billing_key")
    key_hex = manager.get_encryption_key("billing_key", encoding="hex")
    key_base64 = manager.get_encryption_key("billing_key", encoding="base64")
    print(f"  bytes:  {len(key)} bytes, fingerprint {fingerprint(key)}")
    print(f"  hex:    {len(key_hex)} characters")
    print(f"  base64: {len(key_base64)} characters")
    assert key == bytes.fromhex(os.environ["SECUREML_BILLING_KEY"])
    assert bytes.fromhex(key_hex) == base64.b64decode(key_base64) == key

    print("\n2. Key lengths")
    # A secret that already has the requested length is used as it is. Otherwise its
    # SHA-256 hash is cut to the length, so the short key is not a prefix of the long one.
    short_key = manager.get_encryption_key("billing_key", key_bytes=16)
    print(f"  key_bytes=16: {len(short_key)} bytes, prefix of the 32-byte key: {key.startswith(short_key)}")
    assert len(short_key) == 16 and not key.startswith(short_key)
    # Hashing gives at most 32 bytes; a longer key needs a secret of exactly that length.
    show_error("key_bytes=64", manager.get_encryption_key, "billing_key", key_bytes=64)
    os.environ["SECUREML_LONG_KEY"] = secrets.token_hex(64)
    long_key = manager.get_encryption_key("long_key", key_bytes=64)
    print(f"  key_bytes=64 with a 64-byte secret: {len(long_key)} bytes")
    assert len(long_key) == 64

    print("\n3. Hex or text?")
    # An even number of hex digits is decoded as hex. Anything else is taken as text.
    # A space or line break copied along with a hex secret turns it into text, and the
    # result is a different key without any error.
    os.environ["SECUREML_COPIED_KEY"] = os.environ["SECUREML_BILLING_KEY"] + "\n"
    copied_key = manager.get_encryption_key("copied_key")
    print(f"  hex secret:                 fingerprint {fingerprint(key)}")
    print(f"  same secret + line break:   fingerprint {fingerprint(copied_key)}  <- different key")
    assert copied_key != key

    # Text always gives a key of the right length, but hashing adds no strength: whoever
    # can guess the text has the key. Do not use a password here.
    os.environ["SECUREML_TEXT_KEY"] = "example passphrase"
    text_key = manager.get_encryption_key("text_key")
    print(f"  short text secret:          {len(text_key)} bytes, but only as strong as the text")
    assert text_key == hashlib.sha256(b"example passphrase").digest()

    print("\n4. Problems that stop the program instead of giving a weak key")
    message = show_error("missing", manager.get_encryption_key, "payroll_key")
    assert "payroll_key" in message
    os.environ["SECUREML_PAYROLL_KEY"] = ""
    show_error("empty", manager.get_encryption_key, "payroll_key")
    show_error("wrong encoding", manager.get_encryption_key, "billing_key", encoding="base32")
    no_environment = KeyManager(use_env_fallback=False)
    show_error("environment disabled", no_environment.get_encryption_key, "billing_key")

    # get_secret returns the raw value and accepts a default. That is fine for settings,
    # but never give a default for a key: a key in the source code is not secret.
    region = manager.get_secret("billing_region", default="eu-west")
    print(f"\n5. Setting with a default: billing_region = {region}")
    assert region == "eu-west"


def main() -> None:
    # Restore the environment afterwards, and ignore SecureML settings of this machine
    # (with SECUREML_VAULT_URL and SECUREML_VAULT_TOKEN set, Vault would be asked first).
    with mock.patch.dict(os.environ):
        for name in [name for name in os.environ if name.startswith("SECUREML_")]:
            del os.environ[name]
        run()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
