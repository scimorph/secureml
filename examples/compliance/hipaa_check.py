"""
Check a clinic's visit table against HIPAA before and after Safe Harbor de-identification.

Shows how PHI in columns and free text is reported, which metadata the check reads
(deidentification_method, data_encrypted), and what a person still has to verify.

Run:  python examples/compliance/hipaa_check.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml import check_compliance
from secureml.compliance import get_nlp_model

DIRECT_IDENTIFIERS = ["patient_name", "mrn", "phone", "date_of_birth", "admission_date", "zip_code"]


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so check_compliance uses it too
    print("Note: en_core_web_sm is not installed. Patterns such as phone numbers in text are")
    print("still found, but names of people and places in text are not.\n")


def make_visits(n=150):
    rng = np.random.default_rng(3)
    age = rng.integers(20, 98, n)
    admitted = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 360, n), unit="D")
    notes = np.full(n, "came back after a week", dtype=object)
    notes[4] = "daughter answers at 555-555-0142"
    notes[9] = "send letters to patient9@example.com"
    return pd.DataFrame({
        "patient_name": [f"Patient {i}" for i in range(n)],
        "mrn": [f"MRN-{100000 + i}" for i in range(n)],
        "phone": [f"555-555-{i:04d}" for i in range(n)],
        "date_of_birth": admitted - pd.to_timedelta(age * 365.25 + 30, unit="D"),
        "admission_date": admitted,
        "zip_code": rng.choice(["05401", "05701", "03301"], n),
        "state": rng.choice(["VT", "NH"], n),
        "diagnosis": rng.choice(["asthma", "diabetes", "fracture"], n),
        "notes": notes,
        "days_in_hospital": rng.integers(1, 12, n),
    })


def safe_harbor(visits):
    """
    Remove or coarsen the identifiers that Safe Harbor lists.

    Dates become years, ages of 90 and over become one group, and nothing smaller than a
    state is kept. The notes are dropped, because free text cannot be cleaned reliably.
    """
    age = (visits["admission_date"] - visits["date_of_birth"]).dt.days // 365.25
    return pd.DataFrame({
        "age": age.clip(upper=90).astype(int),  # 90 means "90 or older"
        "admission_year": visits["admission_date"].dt.year,
        "state": visits["state"],
        "diagnosis": visits["diagnosis"],
        "days_in_hospital": visits["days_in_hospital"],
    })


def check(title, data, **metadata):
    report = check_compliance({"data": data, **metadata}, regulation="HIPAA", max_samples=len(data))
    print(f"--- {title} ---")
    for issue in report.issues:
        print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
    for warning in report.warnings:
        print(f"  [warning] {warning['component']}: {warning['warning']}")
    for passed in report.passed_checks:
        print(f"  [passed] {passed}")
    print()
    return {issue["component"]: issue["issue"] for issue in report.issues}, report


def main():
    with tempfile.TemporaryDirectory() as folder:
        prepare_language_model(folder)
    visits = make_visits()

    # 1. The raw table without any metadata
    issues, report = check("Raw table, nothing declared", visits)
    for column in DIRECT_IDENTIFIERS:
        assert column in issues["Dataset"], f"{column} was not reported"
    assert "possible phone" in issues["Dataset Content"]
    assert "possible email" in issues["Dataset Content"]
    assert "Data Security" in issues and report.has_warnings()

    # 2. Declaring a method satisfies the metadata checks only. The columns still give it away.
    declared = {"deidentification_method": "Safe Harbor", "data_encrypted": True}
    issues, report = check("Raw table, only declared as de-identified", visits, **declared)
    assert "Dataset" in issues, "a declaration must not hide PHI columns"
    assert "Data Security" not in issues and not report.has_warnings()

    # 3. The table after the work has really been done
    released = safe_harbor(visits)
    issues, report = check("After Safe Harbor", released, **declared)
    assert "Dataset" not in issues and not report.has_warnings()
    assert not set(DIRECT_IDENTIFIERS + ["notes"]) & set(released.columns)
    assert released["age"].max() == 90 and visits["patient_name"].is_unique

    # The word "diabetes" is still reported. A diagnosis is health information, but it is
    # only PHI together with something that identifies the patient, so a person decides here.
    assert "'diabetes'" in issues["Dataset Content"]

    print("Left for a person to verify:")
    print("- The health term above is expected: diagnoses may stay once the identifiers are gone.")
    print("- The checker does not look at ages over 89, which Safe Harbor also restricts.")
    print("- It believes the metadata: it cannot test encryption or the method used.")
    print("- Safe Harbor also requires that you know of no way to re-identify the patients.")


if __name__ == "__main__":
    main()
