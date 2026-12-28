"""
Derive separate keys for separate purposes from one master key.

A clinic stores a single master key, but needs keys for three jobs: replacing patient
numbers by codes, signing export files and encrypting them. Using one key for everything
is risky, as each job can leak something about the key or be used to forge another. With
derive_key, whoever gets hold of one derived key learns neither the others nor the master key.

Run it with:

    python examples/keys/key_derivation.py

The encryption part needs the "cryptography" package and is skipped without it.
"""

import hashlib
import hmac
import json
import os
import secrets
from unittest import mock

from secureml import KeyManager

PATIENTS = [
    {"patient": "P-1001", "ward": "A", "days": 3},
    {"patient": "P-1002", "ward": "B", "days": 5},
    {"patient": "P-1001", "ward": "C", "days": 1},
]


def sign(key: bytes, message: bytes) -> str:
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def encrypt_and_decrypt(key: bytes, wrong_key: bytes, message: bytes) -> None:
    """Encrypt with AES-256-GCM, which also detects changes to the encrypted data."""
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        print("  skipped: install the 'cryptography' package to see this part")
        return

    # A nonce may never be used twice with the same key. It is not secret: store it with the file.
    nonce = os.urandom(12)
    encrypted = AESGCM(key).encrypt(nonce, message, None)
    print(f"  {len(message)} bytes encrypted to {len(encrypted)} bytes (16 of them detect changes)")
    assert b"P-1001" not in encrypted and message not in encrypted
    assert AESGCM(key).decrypt(nonce, encrypted, None) == message
    print("  the encryption key restores the file")
    try:
        AESGCM(wrong_key).decrypt(nonce, encrypted, None)
    except InvalidTag:
        print("  the signing key does not")
    else:
        raise AssertionError("decrypted with the wrong key")


def run() -> None:
    # Normally the deployment provides the master key. It must be random, not a password:
    # derive_key is fast, so an attacker could try many passwords per second.
    os.environ["SECUREML_CLINIC_MASTER"] = secrets.token_hex(32)
    manager = KeyManager()
    master = manager.get_encryption_key("clinic_master")

    # A version in the purpose makes it possible to replace one key later without touching the others
    keys = {
        purpose: manager.derive_key(master, purpose)
        for purpose in ("patient-codes/v1", "export-signature/v1", "export-encryption/v1")
    }
    print("1. Keys")
    print(f"  {len(keys)} purposes, {len(set(keys.values()))} different keys of 32 bytes")
    assert len({master, *keys.values()}) == 4 and all(len(key) == 32 for key in keys.values())
    # Nothing but the master key has to be stored: the same purpose gives the same key again
    assert KeyManager().derive_key(master, "patient-codes/v1") == keys["patient-codes/v1"]
    print("  a new KeyManager derives the same key from the same master key and purpose")

    print("\n2. Codes for patient numbers (HMAC)")
    # Without the key nobody can compute the code of a known patient number.
    # Whoever has the key can, so the coded records are still personal data.
    records = [{**row, "patient": sign(keys["patient-codes/v1"], row["patient"].encode())[:16]} for row in PATIENTS]
    for before, after in zip(PATIENTS, records):
        print(f"  {before['patient']} -> {after['patient']}")
    assert records[0]["patient"] == records[2]["patient"] != records[1]["patient"]

    print("\n3. Signed export file (HMAC)")
    export = json.dumps(records).encode()
    signature = sign(keys["export-signature/v1"], export)
    changed = export.replace(b'"days": 5', b'"days": 9')
    assert changed != export
    # compare_digest takes the same time wherever the first difference is
    original_ok = hmac.compare_digest(signature, sign(keys["export-signature/v1"], export))
    changed_ok = hmac.compare_digest(signature, sign(keys["export-signature/v1"], changed))
    print(f"  original file accepted: {original_ok}, changed file accepted: {changed_ok}")
    assert original_ok and not changed_ok

    print("\n4. Encrypted file with the original records (AES-256-GCM)")
    encrypt_and_decrypt(
        keys["export-encryption/v1"], keys["export-signature/v1"], json.dumps(PATIENTS).encode()
    )

    print("\n5. Mistakes to avoid")
    # Text is used as it is, so the hex form of the master key is a different base key
    master_hex = manager.get_encryption_key("clinic_master", encoding="hex")
    from_hex = manager.derive_key(master_hex, "patient-codes/v1")
    print(f"  hex text and bytes of the master key give the same derived key: {from_hex == keys['patient-codes/v1']}")
    assert from_hex != keys["patient-codes/v1"]
    # The length is not part of the derivation, so use another purpose for another key
    short_key = manager.derive_key(master, "patient-codes/v1", key_bytes=16)
    is_prefix = keys["patient-codes/v1"].startswith(short_key)
    print(f"  a 16-byte key is the first half of the 32-byte key with the same purpose: {is_prefix}")
    assert is_prefix
    try:
        manager.derive_key(master, "patient-codes/v1", key_bytes=64)
    except ValueError as error:
        print(f"  key_bytes=64: {error}")
    else:
        raise AssertionError("expected a ValueError")


def main() -> None:
    # Restore the environment afterwards, and ignore SecureML settings of this machine
    with mock.patch.dict(os.environ):
        for name in [name for name in os.environ if name.startswith("SECUREML_")]:
            del os.environ[name]
        run()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
