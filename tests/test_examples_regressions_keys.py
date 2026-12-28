"""Regression tests for key management problems found by the scripts in examples/keys."""

import pytest

from secureml.key_management import KeyManager


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.delenv("SECUREML_VAULT_URL", raising=False)
    monkeypatch.delenv("SECUREML_VAULT_TOKEN", raising=False)
    return KeyManager()


def test_empty_secret_is_not_a_key(manager, monkeypatch):
    """An empty variable used to give SHA-256 of nothing, a key that anybody can compute."""
    monkeypatch.setenv("SECUREML_SOME_KEY", "")
    with pytest.raises(ValueError, match="empty"):
        manager.get_encryption_key("some_key")


def test_secret_without_value_is_not_a_key(manager, monkeypatch):
    """A Vault entry without a "value" field used to give SHA-256 of "None"."""
    monkeypatch.setattr(manager, "get_secret", lambda name: None)
    with pytest.raises(ValueError, match="empty"):
        manager.get_encryption_key("some_key")


def test_key_is_never_shorter_than_requested(manager, monkeypatch):
    """Requests for more than 32 bytes used to return 32 bytes without a warning."""
    monkeypatch.setenv("SECUREML_SOME_KEY", "ab" * 32)
    with pytest.raises(ValueError, match="64"):
        manager.get_encryption_key("some_key", key_bytes=64)

    monkeypatch.setenv("SECUREML_SOME_KEY", "ab" * 64)
    assert manager.get_encryption_key("some_key", key_bytes=64) == b"\xab" * 64


def test_derived_key_is_never_shorter_than_requested(manager):
    assert len(manager.derive_key(b"k" * 32, "purpose")) == 32
    with pytest.raises(ValueError, match="32"):
        manager.derive_key(b"k" * 32, "purpose", key_bytes=64)
