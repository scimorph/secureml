"""
Audit a dataset and a model with ComplianceAuditor, and keep a record of every audit.

A hotel chain wants to predict which bookings will be cancelled. Before each release somebody
audits the table and the model. ComplianceAuditor runs the same checks as check_compliance and
also writes an audit log, so that the chain can show later what was checked, when, and with
which result. The first audit finds problems; the second one follows the corrections.

Run:  python examples/compliance/auditor_dataset_and_model.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml import ComplianceAuditor, get_audit_logs
from secureml.compliance import get_nlp_model

NOTES = np.array(["late arrival", "quiet room", "two beds"], dtype=object)


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so the auditor uses it too
    print("Note: en_core_web_sm is not installed, so names in free text are not detected.\n")


def make_bookings(n=300):
    rng = np.random.default_rng(6)
    notes = rng.choice(NOTES, n)
    notes[17] = "confirm by mail to guest17@example.com"
    return pd.DataFrame({
        "guest_name": [f"Guest {i}" for i in range(n)],
        "phone": [f"555-01{i % 100:02d}" for i in range(n)],
        "nights": rng.integers(1, 10, n),
        "days_ahead": rng.integers(0, 200, n),
        "note": notes,
        "cancelled": rng.integers(0, 2, n),
    })


def show(title, report):
    print(f"{title}: {len(report.issues)} issues, {len(report.warnings)} warnings, "
          f"{len(report.passed_checks)} passed checks")
    for issue in report.issues:
        print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
    for warning in report.warnings:
        print(f"  [warning] {warning['component']}: {warning['warning']}")


def main():
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the files only

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        prepare_language_model(folder)
        auditor = ComplianceAuditor(regulation="GDPR", log_dir=str(folder / "audit_logs"))
        bookings = make_bookings()

        print("--- First audit ---")
        first = auditor.audit_dataset(
            dataset=bookings,
            dataset_name="bookings_v1",
            metadata={"data_storage_location": "US-East"},
            # Free text is checked in a random sample of 100 rows by default. One address in 300
            # notes would often be missed, so read all of them.
            max_samples=len(bookings),
        )
        show("dataset", first)
        assert {issue["component"] for issue in first.issues} == {"Dataset", "Dataset Content"}
        assert len(first.warnings) == 2

        # The auditor does not look into a model. It reads what the team states about it.
        model = {"model_type": "gradient boosting", "supports_forget_request": False}
        first_model = auditor.audit_model(model, model_name="cancellations_v1")
        show("model", first_model)
        assert [issue["component"] for issue in first_model.issues] == ["Model"]

        print("\n--- Second audit, after corrections ---")
        second = auditor.audit_dataset(
            dataset=bookings[["nights", "days_ahead", "cancelled"]],
            dataset_name="bookings_v2",
            metadata={
                "data_storage_location": "EU",
                "consent_date": "2025-03-01",
                "consent_method": "booking form",
            },
        )
        show("dataset", second)
        second_model = auditor.audit_model(
            {**model, "supports_forget_request": True},
            model_name="cancellations_v2",
            model_documentation={"retraining": "monthly, without the bookings of deleted guests"},
        )
        show("model", second_model)
        for report in (second, second_model):
            assert not report.has_issues() and not report.has_warnings() and report.passed_checks

        print("\n--- What the audit log shows later ---")
        for name in ("dataset_audit_bookings_v1", "model_audit_cancellations_v1",
                     "dataset_audit_bookings_v2", "model_audit_cancellations_v2"):
            events = get_audit_logs(operation_name=name, log_dir=auditor.log_dir)
            check = next(event for event in events if event["event_type"] == "compliance_check")
            problems = [e for e in events if e["event_type"] in ("compliance_issue", "compliance_warning")]
            print(f"  {name:<30}passed: {check['result']!s:<6}{len(problems)} findings recorded")
            assert events[0]["event_type"] == "audit_started" and events[-1]["event_type"] == "audit_closed"
            assert check["result"] == name.endswith("v2")

        # Findings name the column but do not quote its values, so the log is no second copy of
        # the personal data. It is a plain text file: limit who can change it.
        text = "".join(path.read_text(encoding="utf-8") for path in Path(auditor.log_dir).glob("*"))
        assert "contains possible email" in text and "guest17@example.com" not in text
        print("  the log says that 'note' contains an address, but not which one")

        path = folder / "bookings_v1.json"
        path.write_text(json.dumps(first.to_dict(), indent=2), encoding="utf-8")
        assert json.loads(path.read_text(encoding="utf-8"))["compliant"] is False
        print(f"  report.to_dict() saved as JSON, {path.stat().st_size} bytes")

        print("\n--- The same model under other regulations ---")
        for regulation in ("CCPA", "HIPAA", "LGPD"):
            other = ComplianceAuditor(regulation=regulation, log_dir=auditor.log_dir)
            show(regulation, other.audit_model(model, model_name=f"cancellations_{regulation}"))

    print(
        "\nA report without findings means that this checklist found nothing. The entries about"
        "\nconsent, location and the model are statements that nobody has verified."
    )


if __name__ == "__main__":
    main()
