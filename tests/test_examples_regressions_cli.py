"""
Regression tests for command-line bugs found by the examples, without mocks.
"""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
import spacy
from click.testing import CliRunner

from conftest import load_unpatched

cli_module = load_unpatched("secureml.cli")
cli_module.anonymize = load_unpatched("secureml.anonymization").anonymize

READERS = {"csv": pd.read_csv, "json": pd.read_json, "parquet": pd.read_parquet}


@pytest.fixture
def people_csv(tmp_path):
    """Two ages that 60 people share, and 5 ages that only one person has."""
    path = tmp_path / "people.csv"
    pd.DataFrame({
        "age": [30] * 60 + [31] * 60 + [50, 60, 70, 80, 90],
        "city": ["Springfield"] * 125,
        "diagnosis": ["asthma", "flu", "none", "none", "flu"] * 25,
    }).to_csv(path, index=False)
    return path


def k_anonymize(*args):
    return CliRunner().invoke(cli_module.cli, ["anonymization", "k-anonymize", *map(str, args)])


@pytest.mark.parametrize("output_format", READERS)
@pytest.mark.parametrize("quasi_ids", [["-q", "age", "-q", "city"], []])
def test_k_anonymize_writes_groups_of_k(people_csv, tmp_path, output_format, quasi_ids):
    """The command called a function that does not exist. Without -q, all other columns count."""
    output = tmp_path / f"output.{output_format}"
    result = k_anonymize(
        people_csv, output, *quasi_ids, "-s", "diagnosis", "--k", 5, "--format", output_format
    )
    assert result.exit_code == 0, result.output

    data = READERS[output_format](output)
    # The 5 rare ages are suppressed, which mixes text and numbers
    assert "[SUPPRESSED]" in set(data["age"])
    assert data.groupby(["age", "city"]).size().min() >= 5
    assert data["diagnosis"].tolist() == pd.read_csv(people_csv)["diagnosis"].tolist()


@pytest.mark.parametrize("option", ["-q", "-s"])
def test_k_anonymize_reports_unknown_columns(people_csv, tmp_path, option):
    output = tmp_path / "output.csv"
    result = k_anonymize(people_csv, output, option, "zipcode")
    assert result.exit_code == 1
    assert "zipcode" in result.output and "not found" in result.output
    assert not output.exists()


@pytest.fixture
def real_compliance(monkeypatch):
    """The real compliance check, with an empty language model so that nothing is downloaded."""
    compliance = load_unpatched("secureml.compliance")
    compliance._NLP_MODEL = spacy.blank("en")
    monkeypatch.setattr(cli_module, "check_compliance", compliance.check_compliance)


def test_compliance_check_writes_json(tmp_path, real_compliance):
    """ComplianceReport had no to_dict method."""
    path = tmp_path / "members.csv"
    pd.DataFrame({"email": ["a@example.com", "b@example.com"]}).to_csv(path, index=False)
    output = tmp_path / "report.json"
    args = ["compliance", "check", str(path), "-r", "GDPR", "-o", str(output)]
    result = CliRunner().invoke(cli_module.cli, args)
    assert result.exit_code == 0, result.output

    report = json.loads(output.read_text())
    assert report["regulation"] == "GDPR"
    assert report["issues_count"] == len(report["issues"]) > 0
    assert report["warnings_count"] == len(report["warnings"]) > 0
    assert report["passed_checks_count"] == len(report["passed_checks"]) > 0


def test_compliance_check_prints_warnings(tmp_path, real_compliance):
    """The summary printed 'No compliance issues found.' and left out the warnings."""
    path = tmp_path / "counts.csv"
    pd.DataFrame({"visits": [1, 2, 3]}).to_csv(path, index=False)
    result = CliRunner().invoke(cli_module.cli, ["compliance", "check", str(path), "-r", "GDPR"])
    assert result.exit_code == 0, result.output
    assert "No compliance issues found." in result.output
    assert "No explicit record of consent found" in result.output


def generate(monkeypatch, *args):
    generator = load_unpatched("secureml.synthetic")
    monkeypatch.setattr(cli_module, "generate_synthetic_data", generator.generate_synthetic_data)
    monkeypatch.setattr(cli_module, "_identify_sensitive_columns", generator._identify_sensitive_columns)
    return CliRunner().invoke(cli_module.cli, ["synthetic", "generate", *map(str, args)])


def test_generate_reports_unknown_sensitive_columns(people_csv, tmp_path, monkeypatch):
    """A typo was ignored, and the real values of the column stayed in the output."""
    output = tmp_path / "output.csv"
    result = generate(monkeypatch, people_csv, output, "-s", "diagnossis")
    assert result.exit_code == 1
    assert "diagnossis" in result.output and "not found" in result.output
    assert not output.exists()


def test_generate_replaces_exactly_the_columns_it_lists(tmp_path, monkeypatch):
    """Detection ran twice on random samples, so the list could differ from what was replaced."""
    path = tmp_path / "contacts.csv"
    # About half of the values look like an e-mail address: a borderline case
    values = [f"p{i}@example.com" if i % 2 else f"text {i}" for i in range(400)]
    pd.DataFrame({"contact_mail": values}).to_csv(path, index=False)
    outcomes = set()
    for i in range(30):
        output = tmp_path / f"output_{i}.csv"
        result = generate(
            monkeypatch, path, output, "-n", 50, "--sensitivity-sample-size", 10, "--sensitivity-confidence", 0.63
        )
        assert result.exit_code == 0, result.output
        listed = "- contact_mail" in result.output
        replaced = not set(pd.read_csv(output)["contact_mail"]) & set(values)
        assert listed == replaced
        outcomes.add(listed)
    assert outcomes == {True, False}


@pytest.mark.parametrize("args", [["gdrp"], ["gdpr", "--field", "special_category"]])
def test_presets_show_fails_for_unknown_names(tmp_path, args):
    """Both ended with exit code 0, and an unknown field was saved as the text 'None'."""
    output = tmp_path / "preset.json"
    result = CliRunner().invoke(cli_module.cli, ["presets", "show", *args, "--output", str(output)])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert not output.exists()


class VaultStub:
    """Stands in for a connected Vault client, with secrets in a dictionary."""

    def __init__(self, stored):
        self.stored = stored
        self.secrets = self.kv = self.v2 = self

    def is_authenticated(self):
        return True

    def create_or_update_secret(self, path, secret):
        self.stored[path] = secret

    def read_secret_version(self, path):
        return {"data": {"data": self.stored[path]}}


@pytest.fixture
def keys(monkeypatch):
    """Run a keys command, with or without a connection to Vault."""
    from secureml import key_management

    for name in ("SECUREML_VAULT_URL", "SECUREML_VAULT_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    stored = {}

    def run(*args, connected=True):
        if connected:
            fake_hvac = SimpleNamespace(Client=lambda url, token: VaultStub(stored))
            monkeypatch.setattr(key_management, "_HAS_VAULT", True)
            monkeypatch.setattr(key_management, "hvac", fake_hvac, raising=False)
            args = [*args, "-u", "http://127.0.0.1:1", "-t", "example-token"]
        return CliRunner().invoke(cli_module.cli, ["keys", *map(str, args)])

    run.stored = stored
    return run


@pytest.mark.parametrize("args", [
    ["configure-vault", "--test-connection"],
    ["generate-key", "-k", "some_missing_key"],
    ["get-key", "-k", "some_missing_key"],
])
def test_keys_commands_fail_with_an_exit_code(keys, args):
    """They printed a message in red, but ended with exit code 0."""
    result = keys(*args, connected=False)
    assert result.exit_code == 1
    assert "Error:" in result.output


@pytest.mark.parametrize("length", [16, 32, 64])
def test_generated_key_can_be_read_back(keys, length):
    """get-key always returned 32 bytes, so other lengths gave a different key."""
    result = keys("generate-key", "-k", "some_key", "--length", length)
    assert result.exit_code == 0, result.output
    (secret,) = keys.stored.values()

    result = keys("get-key", "-k", "some_key", "--length", length)
    assert result.exit_code == 0, result.output
    assert f"Key: {secret['value']}\n" in result.output


def test_keys_commands_print_ascii_only(keys):
    """Check marks could not be printed to a file or pipe on Windows, after the key was stored."""
    for args in (["configure-vault", "-c"], ["generate-key", "-k", "some_key"], ["get-key", "-k", "some_key"]):
        result = keys(*args)
        assert result.exit_code == 0 and result.output.isascii(), result.output


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_compliance_reads_utf8_files(people_csv, tmp_path, monkeypatch, suffix):
    """Files were read in the locale encoding. PowerShell adds a byte order mark to UTF-8 files."""
    received = {}

    def check(data, model_config, regulation, **options):
        received.update(data, model=model_config)
        return SimpleNamespace(issues=[], warnings=[], passed_checks=[], has_issues=bool, has_warnings=bool)

    monkeypatch.setattr(cli_module, "check_compliance", check)
    path = tmp_path / f"details.{suffix}"
    path.write_text('{"owner": "Zo\u00eb \u0141"}', encoding="utf-8-sig")
    result = CliRunner().invoke(cli_module.cli, [
        "compliance", "check", str(people_csv), "--regulation", "GDPR",
        "--metadata", str(path), "--model-config", str(path),
    ])
    assert received.get("owner") == "Zo\u00eb \u0141", result.output
    assert received["model"] == {"owner": "Zo\u00eb \u0141"}
