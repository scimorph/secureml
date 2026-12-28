"""Check a dataset, a model and a whole pipeline against GDPR, and write a PDF report.

A tour of secureml.compliance in five short examples:
1. check_compliance: one call for one dataset
2. ComplianceAuditor.audit_dataset: the same checks, with a name, metadata and an audit log
3. ComplianceAuditor.audit_model: checks what the team states about a model
4. ComplianceAuditor.audit_pipeline: dataset, preprocessing steps and model together
5. ComplianceAuditor.generate_pdf: the results as a document

The folder examples/compliance has a longer example for each regulation.

Run:  python examples/compliance_examples.py
Optional: pip install "secureml[pdf]" and WeasyPrint's system libraries, for example 5
          python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import logging
import tempfile
from pathlib import Path

import pandas as pd
import spacy
from matplotlib.figure import Figure

from secureml import ComplianceAuditor, check_compliance, get_audit_logs
from secureml.compliance import get_nlp_model

# Sample data about invented people
PATIENTS = pd.DataFrame([
    {
        "id": 1,
        "name": "Alice Smith",
        "age": 30,
        "zipcode": "12345",
        "diagnosis": "Flu",
        "email": "alice.s@example.com",
        "income": 60000,
        "phone": "555-0134",
    },
    {
        "id": 2,
        "name": "Bob Johnson",
        "age": 45,
        "zipcode": "12345",
        "diagnosis": "Diabetes",
        "email": "b.johnson@example.com",
        "income": 85000,
        "phone": "555-0178",
    },
])

# What the team states about the model. The auditor cannot verify any of it.
MODEL_CONFIG = {
    "model_type": "RandomForestClassifier",
    "parameters": {"n_estimators": 100, "max_depth": 5},
    "supports_forget_request": True,  # the only entry that the GDPR check looks at
    "supports_deletion_request": True,  # the CCPA and LGPD checks look at this one
    "data_processing_purpose": "Medical diagnosis prediction",
    "model_storage_location": "EU",
}


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so all checks below use it too
    print("Note: en_core_web_sm is not installed, so names in free text are not detected.\n")


def header(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def basic_check():
    header("Example 1: Basic GDPR compliance check")
    report = check_compliance(data=PATIENTS, regulation="GDPR", max_samples=100)
    print(report)
    print(
        "\nThe report has gaps. It does not name 'diagnosis', although health data is a special"
        "\ncategory under GDPR: the check only knows terms such as 'health_data'. The storage"
        "\nlocation passed because nothing was declared."
    )

    assert report.has_issues()
    assert "email" in report.issues[0]["issue"]
    # Consent and storage location are facts about the dataset as a whole. They belong in the
    # metadata (example 2); the check does not look for them in columns.
    assert "diagnosis" not in report.issues[0]["issue"], "found now: update the text above"
    assert any("consent" in warning["warning"] for warning in report.warnings)


def dataset_audit(auditor):
    header("Example 2: Dataset audit with ComplianceAuditor")
    report = auditor.audit_dataset(
        dataset=PATIENTS,
        dataset_name="patient_records",
        metadata={
            "description": "Patient medical records",
            "data_owner": "Hospital A",
            "consent_date": "2024-01-02",
            "data_storage_location": "EU",
            # The GDPR check does not use these two, so they do not change the result
            "data_retention_period": "5 years",
            "data_encrypted": True,
        },
    )
    print(report)
    assert report.has_issues() and not report.has_warnings()

    # Unlike check_compliance, the auditor records what it did
    logs = get_audit_logs(operation_name="dataset_audit_patient_records", log_dir=auditor.log_dir)
    print("\nEvents in the audit log: " + ", ".join(dict.fromkeys(e["event_type"] for e in logs)))
    assert "compliance_issue" in {entry["event_type"] for entry in logs}


def model_audit(auditor):
    header("Example 3: Model compliance audit")
    report = auditor.audit_model(
        model_config=MODEL_CONFIG,
        model_name="diagnosis_predictor",
        model_documentation={
            "version": "1.0",
            "training_date": "2024-01-01",
            "training_data_description": "Patient records from 2023",
            "model_accuracy": 0.85,
        },
    )
    print(report)
    print("\n'Compliant' rests on a single statement of the team here: supports_forget_request.")
    assert not report.has_issues() and len(report.passed_checks) == 1


def pipeline_audit(auditor):
    header("Example 4: Full pipeline audit")
    # A description of the steps. The auditor looks for words such as "anonym" and "minimiz" in
    # "type". It neither runs the steps nor checks that they were run.
    preprocessing_steps = [
        {
            "name": "data_cleaning",
            "type": "anonymization",
            "input": "raw_data",
            "output": "anonymized_data",
            "parameters": {
                "method": "k-anonymity",
                "k": 2,
                "sensitive_columns": ["diagnosis", "income"],
                "removed_columns": ["id", "name", "email", "phone"],
            },
        },
        {
            "name": "feature_selection",
            "type": "minimization",
            "input": "anonymized_data",
            "output": "minimized_data",
            "parameters": {"selected_features": ["age", "diagnosis", "income"]},
        },
    ]
    results = auditor.audit_pipeline(
        dataset=PATIENTS,
        dataset_name="patient_records",
        model=MODEL_CONFIG,
        model_name="diagnosis_predictor",
        preprocessing_steps=preprocessing_steps,
        metadata={
            "pipeline_version": "1.0",
            "last_updated": "2024-01-01",
            "data_owner": "Hospital A",
            "data_encrypted": True,
        },
    )
    for component, report in results.items():
        print(f"\n--- {component.upper()} ---")
        print(report)

    print(
        "\nThe dataset has issues although an anonymization step is listed, because the raw table was"
        "\npassed in. Audit the table that the model is trained on (see compliance/auditor_pipeline.py)."
    )
    assert list(results) == ["dataset", "preprocessing", "model"]
    assert results["dataset"].has_issues()
    assert len(results["preprocessing"].passed_checks) == 2
    return results


def pdf_report(auditor, results, folder):
    header("Example 5: Generate a PDF report")
    try:
        import weasyprint  # noqa: F401
    except (ImportError, OSError) as error:  # OSError: its system libraries are missing
        print(f"Skipped, because WeasyPrint cannot be used here ({type(error).__name__}).")
        print("Install it with: pip install \"secureml[pdf]\"")
        print("On Windows and macOS it also needs system libraries. See")
        print("https://doc.courtbouillon.org/weasyprint/stable/first_steps.html")
        return

    # The logo is optional. This one is drawn here; use the path of your own image.
    logo = folder / "hospital_logo.png"
    figure = Figure(figsize=(2, 0.6))
    figure.text(0.5, 0.5, "Hospital A", ha="center", va="center", fontsize=16)
    figure.savefig(logo)

    pdf_path = auditor.generate_pdf(
        audit_result=results,
        output_file=str(folder / "compliance_report.pdf"),
        title="Patient Records Pipeline Compliance Audit",
        logo_path=str(logo),
    )
    content = Path(pdf_path).read_bytes()
    print(f"{Path(pdf_path).name}: {len(content) // 1024} KB (deleted when this script ends)")
    assert content.startswith(b"%PDF-")


def main():
    # Audit events go to the log files only, not to the screen
    logging.getLogger("secureml.audit").propagate = False
    logging.getLogger("fontTools").setLevel(logging.ERROR)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        prepare_language_model(folder)
        basic_check()
        auditor = ComplianceAuditor(regulation="GDPR", log_dir=str(folder / "audit_logs"))
        dataset_audit(auditor)
        model_audit(auditor)
        results = pipeline_audit(auditor)
        pdf_report(auditor, results, folder)

    print(
        "\n'Compliant' in a report means that these automatic checks found no issue. It is not a"
        "\nlegal assessment: the checks compare names and entries with a simplified list."
    )


if __name__ == "__main__":
    main()
