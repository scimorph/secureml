"""
Keep an audit trail for a small loan-scoring project.

Shows every log_* method of AuditTrail, closing the trail, and what the log file
on disk looks like.

Run it with:
    python examples/audit/audit_trail.py

No optional extras are needed.
"""

import json
import logging
import tempfile
from pathlib import Path

import pandas as pd

from secureml import AuditTrail, get_audit_logs


def main():
    # Audit events also go to the "secureml" console logger. Keep them in the
    # file only, so that the output of this example stays readable.
    logging.getLogger("secureml.audit").propagate = False

    applicants = pd.DataFrame({
        "customer_id": ["C-001", "C-002", "C-003", "C-004"],
        "email": [f"applicant{i}@example.com" for i in range(1, 5)],
        "income": [42000, 58000, 31000, 77000],
        "approved": [1, 1, 0, 1],
    })

    with tempfile.TemporaryDirectory() as folder:
        # The context is added to every event of this trail.
        audit = AuditTrail(
            "loan_scoring",
            log_dir=folder,
            context={"project": "loans", "environment": "test"},
            regulations=["GDPR"],
        )
        try:
            record_project(audit, applicants)
        except Exception:
            audit.close("error")
            raise
        # Closing writes the last event and releases the file. On Windows the
        # folder could not be deleted while the file is still open.
        audit.close("completed", details={"approved_by": "reviewer_7"})

        show_log(Path(folder), audit, applicants)


def record_project(audit, applicants):
    """Log one event of each kind."""
    # The trail is a record of what the code reports: it does not watch the data
    # itself. Log names and counts, not personal values.
    audit.log_data_access(
        dataset_name="applicants",
        columns_accessed=list(applicants.columns),
        num_records=len(applicants),
        purpose="train a loan model",
        user="analyst_12",
    )

    training_data = applicants.drop(columns=["customer_id", "email"])
    audit.log_data_transformation(
        transformation_type="column_removal",
        input_data="applicants",
        output_data="training_data",
        parameters={"removed": ["customer_id", "email"]},
    )

    # Your own check decides the result; the trail only stores it.
    audit.log_compliance_check(
        check_type="direct_identifiers_removed",
        regulation="GDPR",
        result=not {"customer_id", "email"} & set(training_data.columns),
        details={"columns_left": list(training_data.columns)},
    )

    # A one-rule "model" is enough here: approve above an income threshold.
    threshold = 40000
    predictions = (training_data["income"] > threshold).astype(int)
    audit.log_model_training(
        model_type="income_threshold",
        dataset_name="training_data",
        parameters={"threshold": threshold},
        metrics={"training_accuracy": (predictions == training_data["approved"]).mean()},
        # privacy_parameters is for values such as epsilon. This model was not
        # trained with differential privacy, so nothing is claimed.
    )

    audit.log_model_inference(
        model_id="income_threshold_v1",
        input_data="application A-17 (reference only)",
        output="approved",
        confidence=0.75,
    )

    audit.log_user_request(
        request_type="erasure",
        user_id="C-003",
        details={"received_by": "privacy team"},
        status="pending",
    )

    # An error that the project handles itself still belongs in the trail.
    try:
        training_data["age"]
    except KeyError as error:
        audit.log_error("KeyError", f"Feature step - missing column {error}")

    # log_event covers everything that has no method of its own.
    audit.log_event("model_approved", {"model_id": "income_threshold_v1"})


def show_log(folder, audit, applicants):
    """Read the trail back and check it."""
    log_file, = folder.glob("*.log")
    assert log_file.name == f"loan_scoring_{audit.operation_id}.log"
    text = log_file.read_text()
    print("Log file:", log_file.name)
    print("First line on disk:\n ", text.splitlines()[0])

    events = get_audit_logs(operation_id=audit.operation_id, log_dir=str(folder))
    print(f"\n{len(events)} events:")
    for event in events:
        print(f"  {event['timestamp'][11:19]}  {event['event_type']}")

    training = next(e for e in events if e["event_type"] == "model_training")
    print("\nThe model_training event:")
    print(json.dumps(training, indent=2))

    assert [e["event_type"] for e in events] == [
        "audit_started", "data_access", "data_transformation", "compliance_check",
        "model_training", "model_inference", "user_request", "error",
        "model_approved", "audit_closed",
    ]
    assert len(events) == len(text.splitlines())
    assert all(e["project"] == "loans" for e in events)
    assert events[3]["result"] is True
    assert training["metrics"] == {"training_accuracy": 1.0}
    assert events[-1]["status"] == "completed"
    assert not any(email in text for email in applicants["email"])

    print("\nNo e-mail address was written to the log. Customer ID C-003 was, in the")
    print("erasure request, so the log itself still holds personal data. It is also a")
    print("plain text file: restrict who can read and change it, and set a retention period.")


if __name__ == "__main__":
    main()
