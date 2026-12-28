"""
Prepare patient records for a research group outside the hospital.

The example de-identifies the table along the lines of the HIPAA Safe Harbor method, adds
k-anonymity, runs the HIPAA check before and after, encrypts the file, and writes an audit
trail with an HTML report for the reviewer.

Run:  python examples/use_cases/hospital_research_release.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from cryptography.fernet import Fernet  # installed together with Flower

from secureml import AuditTrail, anonymize, check_compliance, get_audit_logs
from secureml.compliance import get_nlp_model
from secureml.reporting import ReportGenerator

K = 10
QUASI_IDENTIFIERS = ["age_group", "sex", "zip3", "admission_year"]
# Safe Harbor allows the first three ZIP digits only for areas with more than 20,000 people.
# These areas have fewer (list from the HHS guidance, based on the 2000 census).
SMALL_ZIP3 = {"036", "059", "063", "102", "203", "556", "692", "790", "821", "823", "830",
              "831", "878", "879", "884", "890", "893"}


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so check_compliance uses it too
    print("Note: en_core_web_sm is not installed, so names inside text are not detected.\n")


def make_patients(n=1500, seed=11):
    """Invent a table of hospital stays."""
    rng = np.random.default_rng(seed)
    admitted = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1095, n), unit="D")
    age_days = rng.integers(20 * 365, 97 * 365, n)
    stay = rng.poisson(4, n) + 1
    return pd.DataFrame({
        "patient_name": [f"Patient {i}" for i in range(n)],
        "medical_record_number": [f"MRN-{700000 + i}" for i in range(n)],
        "phone": [f"555-555-{i % 10000:04d}" for i in range(n)],
        "date_of_birth": admitted - pd.to_timedelta(age_days, unit="D"),
        "sex": rng.choice(["F", "M"], n),
        "zip_code": rng.choice(["60614", "60629", "53703", "82190"], n, p=[0.4, 0.35, 0.23, 0.02]),
        "admission_date": admitted,
        "discharge_date": admitted + pd.to_timedelta(stay, unit="D"),
        "diagnosis": rng.choice(["type 2 diabetes", "hypertension", "asthma"], n, p=[0.4, 0.4, 0.2]),
        "doctor_notes": [f"Patient {i} asked to be called at 555-555-{i % 10000:04d}" for i in range(n)],
    })


def deidentify(patients):
    """Build a new table from the allowed values, so that nothing is passed on by accident."""
    age = (patients["admission_date"] - patients["date_of_birth"]).dt.days // 365
    age_group = pd.cut(age, [0, 40, 60, 80, 90, 200], right=False,
                       labels=["20-39", "40-59", "60-79", "80-89", "90+"]).astype(str)
    zip3 = patients["zip_code"].str[:3]
    table = pd.DataFrame({
        # Ages above 89 must share one group
        "age_group": age_group,
        "sex": patients["sex"],
        "zip3": zip3.where(~zip3.isin(SMALL_ZIP3), "000"),
        # Of the dates, only the year may stay. Durations are allowed.
        "admission_year": patients["admission_date"].dt.year.astype(str),
        "days_in_hospital": (patients["discharge_date"] - patients["admission_date"]).dt.days,
        "diagnosis": patients["diagnosis"],
    })
    # Random order and a new index: the row position would lead back to the hospital's table
    return table.sample(frac=1).reset_index(drop=True)


def check(table, metadata, title, audit):
    """Run the HIPAA check on all rows, print it and record the result."""
    report = check_compliance({"data": table, **metadata}, regulation="HIPAA", max_samples=len(table))
    audit.log_compliance_check("hipaa_check", "HIPAA", not report.has_issues(), report.summary())
    print(f"--- HIPAA check: {title} ---")
    for issue in report.issues:
        print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
    for warning in report.warnings:
        print(f"  [warning] {warning['component']}: {warning['warning']}")
    print()
    return report


def prepare_release(patients, folder, audit):
    audit.log_data_access("hospital_stays", list(patients.columns), len(patients), "research release",
                          user="data_steward_3")
    before = check(patients, {}, "hospital table", audit)

    table = deidentify(patients)
    audit.log_data_transformation("de-identification", "hospital_stays", "deidentified_stays",
                                  {"columns_kept": list(table.columns)})

    # Safe Harbor says nothing about rare combinations, such as the only woman of 90+ in one
    # area. k-anonymity makes sure that every combination is shared by at least K stays.
    release = anonymize(table, method="k-anonymity", k=K, quasi_identifier_columns=QUASI_IDENTIFIERS,
                        sensitive_columns=["days_in_hospital", "diagnosis"]).reset_index(drop=True)
    audit.log_data_transformation("k-anonymity", "deidentified_stays", "release",
                                  {"k": K, "quasi_identifiers": QUASI_IDENTIFIERS})

    # Give the key to the research group over a different channel than the file.
    key = Fernet.generate_key()
    encrypted = folder / "release.csv.enc"
    encrypted.write_bytes(Fernet(key).encrypt(release.to_csv(index=False).encode()))
    audit.log_data_transformation("encryption", "release", encrypted.name, {"algorithm": "Fernet"})

    # The checker cannot verify these two statements: they must describe what was really done.
    metadata = {"deidentification_method": "Safe Harbor", "data_encrypted": True}
    after = check(release, metadata, "release", audit)
    return before, table, release, after


def main():
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the file only
    patients = make_patients()

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        prepare_language_model(folder)
        audit = AuditTrail("research_release", log_dir=str(folder / "logs"), regulations=["HIPAA"])
        status = "error"
        try:
            before, table, release, after = prepare_release(patients, folder, audit)
            status = "waiting_for_review"
        finally:
            audit.close(status)

        generator = ReportGenerator(templates_dir=str(folder / "templates"))
        compliance_html = generator.generate_compliance_report(after, str(folder / "compliance.html"))
        logs = get_audit_logs(operation_id=audit.operation_id, log_dir=str(folder / "logs"))
        audit_html = generator.generate_audit_report(logs, str(folder / "audit.html"))
        pages = [Path(page).read_text(encoding="utf-8") for page in (compliance_html, audit_html)]
        encrypted = (folder / "release.csv.enc").read_bytes()

    print("First rows of the release:")
    print(release.head(4).to_string(index=False))
    groups = release.groupby(QUASI_IDENTIFIERS)
    suppressed = int((release["sex"] == "[SUPPRESSED]").sum())
    print(f"\nSmallest group: {table.groupby(QUASI_IDENTIFIERS).size().min()} stay(s) before "
          f"k-anonymity, {groups.size().min()} after")
    print(f"Rows: {len(patients)} -> {len(release)}, of which {suppressed} with suppressed values")
    print(f"Groups that all share one diagnosis: {int((groups['diagnosis'].nunique() == 1).sum())}")
    print(f"Audit events: {len(logs)}; reports written: compliance.html, audit.html")

    found_before = next(i["issue"] for i in before.issues if i["component"] == "Dataset")
    for column in ("patient_name", "medical_record_number", "phone", "date_of_birth", "zip_code",
                   "admission_date", "discharge_date"):
        assert column in found_before, f"{column} was not reported"
    assert groups.size().min() >= K
    assert "821" not in set(release["zip3"])
    assert b"diabetes" not in encrypted
    assert not any(name in page for name in patients["patient_name"].head(20) for page in pages)
    # What is left is the diagnosis itself, which the research needs.
    assert [i["component"] for i in after.issues] == ["Dataset Content"]
    assert "diagnosis" in after.issues[0]["issue"] and not after.has_warnings()

    print("\nThe remaining finding is the diagnosis column: the check reports health terms even")
    print("when nobody can be identified, so a person has to decide. The result is de-identified,")
    print("not anonymous beyond doubt: Safe Harbor also requires that the hospital knows of no way")
    print("to identify a patient, and k-anonymity does not hide what a whole group has in common.")


if __name__ == "__main__":
    main()
