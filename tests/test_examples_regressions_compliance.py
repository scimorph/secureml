"""Regression tests for compliance problems found while writing the examples."""

import subprocess
import sys

import pandas as pd
import pytest
import spacy

from conftest import load_unpatched

compliance = load_unpatched("secureml.compliance")


@pytest.fixture(autouse=True)
def blank_language_model(monkeypatch):
    # A blank model avoids a download when en_core_web_sm is not installed
    monkeypatch.setattr(compliance, "_NLP_MODEL", spacy.blank("en"))


@pytest.mark.parametrize(
    "regulation,column",
    [
        ("GDPR", "health_data"),
        ("GDPR", "Religious Beliefs"),
        ("GDPR", "employee_race"),
        ("LGPD", "vida_sexual"),
    ],
)
def test_sensitive_category_columns_are_reported(regulation, column):
    data = pd.DataFrame({column: [1, 2], "visits": [3, 4]})
    report = compliance.check_compliance(data, regulation=regulation)
    issues = [i["issue"] for i in report.issues if i["component"] == "Dataset"]
    assert issues == [f"Personal data identified in columns: {column}"]


def test_sensitive_categories_match_whole_words_only():
    data = pd.DataFrame({"trace_id": [1, 2], "embraced": [3, 4]})
    assert compliance.identify_personal_data(data)["columns"] == []


def test_hipaa_check_reports_common_identifier_columns():
    identifiers = ["patient_name", "MedicalRecordNumber", "phone", "date_of_birth", "zip_code",
                   "Email Address", "ip", "discharge_date"]
    allowed = ["sex", "zip3", "admission_year", "diagnosis_code", "relationship", "updated"]
    data = pd.DataFrame({column: [1, 2] for column in identifiers + allowed})
    report = compliance.check_compliance(data, regulation="HIPAA")
    issues = [i["issue"] for i in report.issues if i["component"] == "Dataset"]
    assert issues == ["Protected Health Information found in columns: " + ", ".join(identifiers)]


def test_presets_are_read_as_utf8_on_every_platform():
    # Without UTF-8 mode, Windows reads text files in the encoding of its language settings
    code = (
        "import importlib.util, sys;"
        "spec = importlib.util.spec_from_file_location('presets', sys.argv[1]);"
        "presets = importlib.util.module_from_spec(spec);"
        "spec.loader.exec_module(presets);"
        "print(ascii(presets.get_preset_field('lgpd', 'sensitive_personal_data')))"
    )
    path = sys.modules["secureml.presets"].__file__
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", code, path], capture_output=True, text=True, check=True
    )
    assert "dado_gen\\xe9tico" in result.stdout


@pytest.mark.parametrize(
    "text,finding",
    [
        ("write to ann@example.com", "email"),
        ("call 555-555-0108 first", "phone"),
        ("number 000-12-3456", "ssn"),
    ],
)
def test_hipaa_check_reports_identifiers_in_text(text, finding):
    findings = compliance.identify_phi(pd.DataFrame({"notes": ["nothing", text]}))["content_findings"]
    assert f"notes: contains possible {finding}" in findings  # "exam" in "example" is reported too


def test_lgpd_check_accepts_column_names_without_accents_or_underscores():
    columns = ["endereco", "Data de Nascimento", "conviccao_religiosa", "convic\u00e7\u00e3o_religiosa"]
    data = pd.DataFrame({column: [1, 2] for column in columns + ["parcelas"]})
    report = compliance.check_compliance(data, regulation="LGPD")
    issues = [i["issue"] for i in report.issues if i["component"] == "Dataset"]
    assert issues == ["Personal data identified in columns: " + ", ".join(columns)]


def test_cpf_in_text_is_reported():
    data = pd.DataFrame({"observacao": ["cliente antigo", "CPF 000.000.001-91 confirmado"]})
    findings = compliance.identify_personal_data(data)["content_findings"]
    assert findings == ["observacao: contains possible cpf"]


@pytest.mark.parametrize("search", ["identify_personal_data", "identify_phi"])
@pytest.mark.parametrize("column", ["message", "description"])
def test_text_columns_are_not_mistaken_for_identifiers(search, column):
    # "message" contains "age" and "description" contains "ip", so their text was not read
    data = pd.DataFrame({column: ["write to kim@example.com"]})
    result = getattr(compliance, search)(data)
    assert result["columns"] == []
    assert f"{column}: contains possible email" in result["content_findings"]


def test_short_identifiers_are_found_as_words():
    data = pd.DataFrame({column: [1] for column in ["age", "customer_age", "clientIp", "Age Group"]})
    assert compliance.identify_personal_data(data)["columns"] == list(data.columns)
