"""
Check a Brazilian credit cooperative's loan data against the LGPD, step by step.

Shows the metadata that the LGPD check reads (legal basis, data protection officer,
security measures, encryption, international transfer) and the model settings for
automated decisions.

Run:  python examples/compliance/lgpd_check.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in English text)
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml import check_compliance
from secureml.compliance import get_nlp_model


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so check_compliance uses it too


def make_loans(n=120):
    """Invented customers. The LGPD check looks for Portuguese column names, as used here."""
    rng = np.random.default_rng(11)
    notes = np.full(n, "sem pendencias", dtype=object)
    notes[5] = "informou o CPF 000.000.005-00 no balcao"
    return pd.DataFrame({
        "nome": [f"Cliente {i}" for i in range(n)],
        "cpf": [f"000.000.{i:03d}-00" for i in range(n)],  # not valid CPF numbers
        "email": [f"cliente{i}@example.com" for i in range(n)],
        "endereco": [f"Rua Exemplo, {i}" for i in range(n)],
        "observacao": notes,
        "renda_mensal": rng.integers(1500, 12000, n),  # monthly income
        "parcelas": rng.choice([12, 24, 36], n),  # instalments
        "atrasou": rng.random(n) < 0.15,  # paid late
    })


def show(title, report):
    print(f"--- {title} ---")
    for issue in report.issues:
        print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
    for warning in report.warnings:
        print(f"  [warning] {warning['component']}: {warning['warning']}")
    if not report.has_issues() and not report.has_warnings():
        print(f"  no findings, {len(report.passed_checks)} checks passed")
    print()


def main():
    with tempfile.TemporaryDirectory() as folder:
        prepare_language_model(folder)
    loans = make_loans()

    # The model rejects applications by itself, and the data goes to a cloud abroad
    model = {"uses_automated_decisions": True}
    transfer = {"international_transfer": True}

    # 1. Nothing is documented yet
    first = check_compliance(
        {"data": loans, **transfer}, model, regulation="LGPD", max_samples=len(loans)
    )
    show("Raw table, nothing documented", first)
    if "ORG entity" in str(first.issues):
        print("(\"ORG entity\" is a false alarm: the English language model misreads the Portuguese text.)\n")
    issues = {i["component"]: i["issue"] for i in first.issues if i["component"] != "Model"}
    assert issues["Dataset"].endswith("nome, cpf, email, endereco")
    assert "possible cpf" in issues["Dataset Content"]
    assert "legal basis" in issues["Metadata"] and "Data Transfer" in issues
    model_issues = [i["issue"] for i in first.issues if i["component"] == "Model"]
    assert any("human review" in issue for issue in model_issues)
    warned = [w["component"] for w in first.warnings]
    assert "Organization" in warned and warned.count("Data Security") == 2

    # 2. The organisation documents what it really does. The checker believes these values.
    documented = {
        "processing_basis": "Credit protection",  # one of the ten legal bases of article 7
        "data_protection_officer_appointed": True,  # the "encarregado"
        "security_measures_implemented": True,
        "data_encrypted": True,
        "international_transfer": True,
        "international_transfer_mechanism": "Standard contractual clauses",
    }
    model = {
        "uses_automated_decisions": True,
        "allows_human_review": True,
        "supports_deletion_request": True,
        "supports_access_request": True,
    }
    second = check_compliance(
        {"data": loans, **documented}, model, regulation="LGPD", max_samples=len(loans)
    )
    show("Same table, organisation and model documented", second)
    # Paperwork does not change the data: only the findings about the table are left
    assert {i["component"] for i in second.issues} == {"Dataset", "Dataset Content"}
    assert not second.has_warnings()

    # 3. The model does not need to know who the customer is
    reduced = loans[["renda_mensal", "parcelas", "atrasou"]]
    third = check_compliance({"data": reduced, **documented}, model, regulation="LGPD")
    show("Only the columns that the model needs", third)
    assert not third.has_issues() and not third.has_warnings()

    unique = (~reduced.duplicated(["renda_mensal", "parcelas"], keep=False)).mean()
    print(f"{unique:.0%} of the rows still have a unique income and number of instalments, so")
    print("the table is pseudonymous at best, not anonymous, and the LGPD still applies to it.")
    print("The checker compares names and declarations. It cannot judge whether the legal basis")
    print("is the right one. Sensitive data needs a legal basis of its own (article 11).")
    assert unique > 0.5


if __name__ == "__main__":
    main()
