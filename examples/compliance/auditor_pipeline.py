"""
Audit a whole machine learning pipeline against GDPR and write the result as a PDF.

A bicycle rental company predicts how often members will rent. ComplianceAuditor.audit_pipeline
looks at three parts at once: the data that reaches the model, the preprocessing steps and the
model. The first version of the pipeline has problems in all of them, the second does not.
generate_pdf turns the result into a document for the data protection officer.

Run:  python examples/compliance/auditor_pipeline.py
Optional: pip install "secureml[pdf]" and WeasyPrint's system libraries, for PDF instead of HTML
          python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from sklearn.linear_model import LinearRegression

from secureml import ComplianceAuditor, anonymize, get_audit_logs
from secureml.compliance import get_nlp_model

K = 5
FEATURES = ["age", "tenure_months"]


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so the auditor uses it too
    print("Note: en_core_web_sm is not installed, so names in free text are not detected.\n")


def can_write_pdf():
    try:
        import weasyprint  # noqa: F401
    except (ImportError, OSError):  # OSError: the package is there, but not its system libraries
        return False
    return True


def make_members(n=1000, seed=11):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 60, n)
    return pd.DataFrame({
        "name": [f"Member {i}" for i in range(n)],
        "email": [f"member{i}@example.com" for i in range(n)],
        "age": rng.integers(18, 80, n),
        "tenure_months": tenure,
        "rentals": rng.poisson(2 + tenure / 10),
    })


class Pipeline:
    """Runs preprocessing steps and writes down what it ran, so that the record is not made up."""

    def __init__(self, data):
        self.data = data
        self.steps = []

    def run(self, name, step_type, function, **parameters):
        before = list(self.data.columns)
        self.data = function(self.data, **parameters)
        # The auditor recognizes the kind of step by words in "type", such as "select" or
        # "anonym". It does not look at what the step did.
        self.steps.append({
            "name": name, "type": step_type, "parameters": parameters,
            "input": ", ".join(before), "output": ", ".join(self.data.columns),
        })


def select_columns(data, columns):
    return data[columns]


def k_anonymize(data, k, sensitive_columns):
    released = anonymize(data, method="k-anonymity", k=k, sensitive_columns=sensitive_columns)
    # Suppressed rows hold text instead of numbers, which a model cannot use
    kept = released[(released[FEATURES] != "[SUPPRESSED]").all(axis=1)]
    return kept.astype({column: float for column in FEATURES}).reset_index(drop=True)


def show(title, results):
    print(f"--- {title} ---")
    for part, report in results.items():
        print(f"{part}: {len(report.issues)} issues, {len(report.warnings)} warnings, "
              f"{len(report.passed_checks)} passed checks")
        for issue in report.issues:
            print(f"  [{issue['severity']}] {issue['issue']}")
        for warning in report.warnings:
            print(f"  [warning] {warning['warning']}")
    print()


def main():
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the files only
    logging.getLogger("fontTools").setLevel(logging.ERROR)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        prepare_language_model(folder)
        auditor = ComplianceAuditor(regulation="GDPR", log_dir=str(folder / "logs"))
        members = make_members()

        # Version 1 trains on the raw table. A model object only tells the auditor its type and
        # parameters, so everything else counts as missing.
        model = LinearRegression().fit(members[FEATURES], members["rentals"])
        first = auditor.audit_pipeline(
            dataset=members, dataset_name="rentals_v1", model=model, model_name="demand_v1", preprocessing_steps=[]
        )
        show("Version 1: raw data", first)
        assert list(first) == ["dataset", "preprocessing", "model"]
        assert first["dataset"].has_issues() and first["model"].has_issues()
        assert len(first["preprocessing"].warnings) == 2

        # Version 2 leaves out what the model does not need and makes the rest coarser
        pipeline = Pipeline(members)
        pipeline.run("keep features", "column_selection", select_columns, columns=[*FEATURES, "rentals"])
        pipeline.run("coarsen", "k_anonymization", k_anonymize, k=K, sensitive_columns=["rentals"])
        train = pipeline.data
        groups = train.groupby(FEATURES).size()
        print(f"Version 2 trains on {len(train)} of {len(members)} rows, smallest group: {groups.min()} members")
        assert groups.min() >= K and len(train) > 0.9 * len(members)
        model = LinearRegression().fit(train[FEATURES], train["rentals"])

        # Audit the data that reaches the model, not the raw table. The other entries are
        # statements by the company: the auditor cannot verify them.
        second = auditor.audit_pipeline(
            dataset=train,
            dataset_name="rentals_v2",
            model={
                "model_type": type(model).__name__,
                "supports_forget_request": True,  # retrained every month without deleted members
            },
            model_name="demand_v2",
            preprocessing_steps=pipeline.steps,
            metadata={"consent_obtained": True, "consent_date": "2025-02-01", "data_storage_location": "EU"},
        )
        show("Version 2: selected columns, k-anonymity", second)
        assert not any(report.has_issues() or report.has_warnings() for report in second.values())

        # Both audits are in the log, with the preprocessing steps and their parameters
        logs = get_audit_logs(operation_name="pipeline_audit_rentals_v2_demand_v2", log_dir=auditor.log_dir)
        steps = [entry for entry in logs if entry["event_type"] == "data_transformation"]
        print("Preprocessing in the audit log:")
        for entry in steps:
            print(f"  {entry['transformation_type']}: {entry['parameters']}")
        assert len(steps) == 2 and logs[-1]["details"]["compliant"] is True

        # The file name decides about the format: without WeasyPrint, HTML still works
        pdf = can_write_pdf()
        path = folder / ("audit.pdf" if pdf else "audit.html")
        auditor.generate_pdf(first, str(path), title="Rental demand, version 1")
        content = path.read_bytes()
        print(f"\nReport for version 1: {path.name}, {len(content) // 1024} KB")
        if not pdf:
            print("  (HTML, because WeasyPrint or its system libraries are missing)")
        assert content.strip().startswith(b"%PDF-" if pdf else b"<!DOCTYPE")

    print("\nThe auditor compares names and entries with a checklist. A clean result does not mean the")
    print("pipeline complies with GDPR, and k-anonymous data can still be personal data.")


if __name__ == "__main__":
    main()
