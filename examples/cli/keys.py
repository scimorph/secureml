"""
Create and read encryption keys in HashiCorp Vault from the command line.

An administrator checks the connection, creates a key for a new project, and reads it back:

    secureml keys configure-vault --test-connection
    secureml keys generate-key --key-name NAME
    secureml keys get-key --key-name NAME

The example starts a small stand-in for Vault on this computer, so that it runs anywhere. It
also shows how a script notices a failure, and that Python code gets the same key.

Run it from any folder:

    python examples/cli/keys.py

Needs the optional Vault client: pip install secureml[vault]
"""

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import hvac  # noqa: F401
except ImportError:
    print("This example needs the Vault client. Install it with: pip install secureml[vault]")
    sys.exit(0)

from secureml import KeyManager

TOKEN = "example-token"


class FakeVault(BaseHTTPRequestHandler):
    """The few answers of Vault's HTTP interface that SecureML needs. Not a secret store!"""

    stored = {}  # path -> secret, kept in memory only

    def handle_request(self):
        # Read the body first, also if the request is refused
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.headers.get("X-Vault-Token") != TOKEN:
            status, answer = 403, {"errors": ["permission denied"]}
        elif self.path == "/v1/auth/token/lookup-self":
            status, answer = 200, {"data": {"policies": ["secureml"]}}
        elif self.command in ("POST", "PUT"):
            self.stored[self.path] = json.loads(body)["data"]
            status, answer = 200, {"data": {"version": 1}}
        elif self.path in self.stored:
            status, answer = 200, {"data": {"data": self.stored[self.path], "metadata": {"version": 1}}}
        else:
            status, answer = 404, {"errors": []}
        content = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    do_GET = do_POST = do_PUT = handle_request

    def log_message(self, *args):
        pass  # no request log in the output


def secureml_keys(environment, *args):
    """Run `secureml keys ...`, print command and output, and return the finished process."""
    print("$ secureml keys " + " ".join(args))
    # -W: Python warns about -m because importing secureml already imports secureml.cli
    command = [sys.executable, "-W", "ignore", "-m", "secureml.cli", "keys", *args]
    result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=120)
    # stderr also holds log messages. Click starts the reason of a failure with "Error:"
    error = result.stderr[result.stderr.find("Error:"):] if "Error:" in result.stderr else ""
    # get-key prints the key itself. Do not let it end up in log files, as here
    output = re.sub(r"(Key: \w{4})\w+", r"\1... (hidden by this example)", result.stdout + error)
    print(output.rstrip())
    print(f"exit code {result.returncode}\n")
    return result


def run(url):
    # Give the token in the environment, not with --vault-token: other users of the computer
    # may see the arguments of a command, and the shell saves them in its history.
    environment = {name: value for name, value in os.environ.items() if not name.startswith("SECUREML_")}
    environment.update(SECUREML_VAULT_URL=url, SECUREML_VAULT_TOKEN=TOKEN, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")

    assert secureml_keys(environment, "configure-vault", "--test-connection").returncode == 0

    # Creating a key with an existing name replaces it. Data that needs the old key is then
    # only readable with an older version from Vault.
    created = secureml_keys(environment, "generate-key", "--key-name", "survey_key")
    assert created.returncode == 0
    (secret,) = FakeVault.stored.values()
    assert re.fullmatch("[0-9a-f]{64}", secret["value"])  # 32 bytes as hex
    assert secret["value"] not in created.stdout

    shown = secureml_keys(environment, "get-key", "--key-name", "survey_key")
    assert shown.returncode == 0 and secret["value"] in shown.stdout

    # Python code reads the same key
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"
    key = KeyManager(vault_url=url, vault_token=TOKEN, use_env_fallback=False).get_encryption_key("survey_key")
    print(f"KeyManager in Python gives the same key: {key.hex() == secret['value']}\n")
    assert key.hex() == secret["value"]

    print("Failures: a script can rely on the exit code")
    assert secureml_keys(environment, "get-key", "--key-name", "payroll_key").returncode == 1
    environment["SECUREML_VAULT_TOKEN"] = "wrong-token"
    assert secureml_keys(environment, "configure-vault", "--test-connection").returncode == 1

    print("Good to know")
    print("  - Without a connection, get-key uses the variable SECUREML_SURVEY_KEY if it is set.")
    print("    Test the connection first if the key has to come from Vault.")
    print("  - A key with another length needs the same --length in generate-key and get-key.")
    print("  - Keep --encoding hex when you create a key: a base64 key is used as text, and")
    print("    SecureML derives a different key from it.")


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVault)  # port 0: any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run(f"http://127.0.0.1:{server.server_port}")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
