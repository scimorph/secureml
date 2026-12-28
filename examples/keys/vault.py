"""
Keep encryption keys in HashiCorp Vault with KeyManager.

The example starts a small stand-in for Vault on this computer, so that it runs anywhere. It
stores, reads and replaces a key, then stops the server to show what happens in an outage.

Run it with:

    python examples/keys/vault.py

Needs the optional Vault client: pip install secureml[vault]

To use a real Vault server, set these variables and create KeyManager() without arguments:

    SECUREML_VAULT_URL=https://vault.example.com:8200
    SECUREML_VAULT_TOKEN=<a token of this application>

Use https, and a token that may only access the paths below, never the root token. KeyManager
needs a "KV version 2" engine mounted at "secret". The key "billing_key" is the field "value" of

    secret/secureml/data/billing_key     (vault_path="secureml", the default)

so the command line equivalent of set_secret("billing_key", ...) is

    vault kv put -mount=secret secureml/data/billing_key value=...
"""

import hashlib
import json
import logging
import os
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

try:
    import hvac  # noqa: F401
except ImportError:
    print("This example needs the Vault client. Install it with: pip install secureml[vault]")
    sys.exit(0)

from secureml import KeyManager

TOKEN = "example-token"


class FakeVault(BaseHTTPRequestHandler):
    """The few answers of Vault's HTTP interface that KeyManager needs. Not a secret store!"""

    versions = {}  # path -> list of stored values, kept in memory only

    def answer(self, status, body):
        content = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def handle_request(self):
        # Read the body first, also if the request is refused
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.headers.get("X-Vault-Token") != TOKEN:
            return self.answer(403, {"errors": ["permission denied"]})
        if self.path == "/v1/auth/token/lookup-self":
            return self.answer(200, {"data": {"policies": ["secureml"]}})
        if self.command in ("POST", "PUT"):
            self.versions.setdefault(self.path, []).append(json.loads(body)["data"])
            return self.answer(200, {"data": {"version": len(self.versions[self.path])}})
        if self.path in self.versions:
            stored = self.versions[self.path]
            return self.answer(200, {"data": {"data": stored[-1], "metadata": {"version": len(stored)}}})
        return self.answer(404, {"errors": []})

    do_GET = do_POST = do_PUT = handle_request

    def log_message(self, *args):
        pass  # no request log in the output


class Messages(logging.Handler):
    """Collect the log messages of KeyManager, to print them at the right place."""

    def __init__(self):
        super().__init__()
        self.texts = []

    def emit(self, record):
        self.texts.append(f"{record.levelname}: {record.getMessage()}")

    def show(self):
        for text in self.texts:
            print(f"  log   {text[:110]}")
        found, self.texts = self.texts, []
        return found


def fingerprint(key):
    """Identify a key in the output without printing the key itself."""
    return hashlib.sha256(b"fingerprint" + key).hexdigest()[:8]


def run(server, messages):
    url = f"http://127.0.0.1:{server.server_port}"

    print("1. Store and read a key")
    # In an application, leave out both arguments and set the environment variables instead
    manager = KeyManager(vault_url=url, vault_token=TOKEN, use_env_fallback=False)
    assert manager.vault_client is not None, "the connection failed"
    secret = secrets.token_hex(32)
    assert manager.set_secret("billing_key", secret)
    key = manager.get_encryption_key("billing_key")
    print(f"  stored at {', '.join(FakeVault.versions)}")
    print(f"  read back: {len(key)} bytes, fingerprint {fingerprint(key)}")
    assert key == bytes.fromhex(secret)
    messages.show()

    print("\n2. Replace the key")
    assert manager.set_secret("billing_key", secrets.token_hex(32))
    new_key = manager.get_encryption_key("billing_key")
    print(f"  now fingerprint {fingerprint(new_key)}. KeyManager always reads the newest version,")
    print("  so decrypt or re-encrypt existing data before you replace its key.")
    assert new_key != key
    messages.show()

    print("\n3. A wrong token")
    # The constructor does not raise. Check vault_client if Vault is required.
    refused = KeyManager(vault_url=url, vault_token="wrong-token", use_env_fallback=False)
    print(f"  connected: {refused.vault_client is not None}")
    assert refused.vault_client is None
    assert any("authenticate" in text for text in messages.show())

    print("\n4. Vault goes down")
    os.environ["SECUREML_BILLING_KEY"] = secrets.token_hex(32)  # e.g. left over from development
    with_fallback = KeyManager(vault_url=url, vault_token=TOKEN)  # use_env_fallback=True
    assert with_fallback.get_encryption_key("billing_key") == new_key, "Vault should come first"
    messages.show()
    server.shutdown()
    server.server_close()

    other_key = with_fallback.get_encryption_key("billing_key")
    print(f"  with the environment as fallback: fingerprint {fingerprint(other_key)}")
    assert other_key == bytes.fromhex(os.environ["SECUREML_BILLING_KEY"]) != new_key
    assert any("Error retrieving secret" in text for text in messages.show())
    print("  The program goes on with a different key, and only the log says so. Data encrypted")
    print("  now cannot be read with the key in Vault later.")

    try:
        manager.get_encryption_key("billing_key")
    except ValueError as error:
        print(f"\n  with use_env_fallback=False: ValueError: {error}")
    else:
        raise AssertionError("expected an error without Vault and without fallback")
    messages.show()
    print("  Stopping is the safer behaviour for keys that protect stored data.")

    stored = manager.set_secret("billing_key", secrets.token_hex(32))
    print(f"\n  set_secret during the outage returns {stored}: check it, it does not raise")
    assert stored is False
    messages.show()


def main():
    logger = logging.getLogger("secureml.key_management")
    messages = Messages()
    logger.addHandler(messages)
    logger.propagate = False

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVault)  # port 0: any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # Ignore the SecureML settings and proxies of this computer, and restore them afterwards
        with mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
            for name in [name for name in os.environ if name.startswith("SECUREML_")]:
                del os.environ[name]
            run(server, messages)
    finally:
        server.shutdown()
        server.server_close()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
