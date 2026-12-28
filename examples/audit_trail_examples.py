"""Audit trails for a small credit scoring project, in four steps.

1. AuditTrail: record what a preprocessing step does
2. audit_function: record every call of a function
3. get_audit_logs: read the records back
4. ReportGenerator: turn them into an HTML report

An audit trail stores what the code tells it. It does not check whether that is true, and it is a
plain text file, so restrict who can read and change it. See examples/audit/ for a closer look.

Run it from any folder:

    python examples/audit_trail_examples.py
"""

import datetime
import logging
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score

from secureml import anonymize
from secureml.audit import AuditTrail, audit_function, get_audit_logs
from secureml.reporting import ReportGenerator

SEPARATOR = "\n" + "=" * 50 + "\n"
QUASI_IDENTIFIERS = ["age", "income"]


def make_customers(n=400, seed=1):
    """Invent customers of a bank."""
    rng = np.random.default_rng(seed)
    income = rng.normal(60000, 15000, n).round(-3)
    return pd.DataFrame({
        "name": [f"Customer {i}" for i in range(n)],
        "age": rng.integers(20, 70, n),
        "income": income,
        "email": [f"customer{i}@example.com" for i in range(n)],
        "repaid": (income + rng.normal(0, 12000, n) > 52000).astype(int),
    })


def basic_audit_trail(customers, log_dir):
    """Example 1: Basic Audit Trail Creation and Usage"""
    started = time.perf_counter()
    audit = AuditTrail(
        operation_name="data_preprocessing_example",
        log_dir=log_dir,
        # The context is added to every entry
        context={"project": "credit_scoring", "environment": "development"},
        regulations=["GDPR"],
    )

    audit.log_data_access(
        dataset_name="customer_data",
        columns_accessed=list(customers.columns),
        num_records=len(customers),
        purpose="data_preparation",
        user="analyst_123",
    )

    # Do the work first and log it afterwards, so that the log never promises too much
    reduced = customers.drop(columns=["name", "email"])
    anonymized = anonymize(reduced, method="k-anonymity", k=3, sensitive_columns=["repaid"])
    audit.log_data_transformation(
        transformation_type="anonymization",
        input_data="raw_customer_data",
        output_data="anonymized_customer_data",
        parameters={"method": "k-anonymity", "k": 3, "quasi_identifiers": QUASI_IDENTIFIERS},
    )

    smallest_group = anonymized.groupby(QUASI_IDENTIFIERS).size().min()
    audit.log_compliance_check(
        check_type="data_minimization",
        regulation="GDPR",
        result=smallest_group >= 3 and "email" not in anonymized,
        details={
            "columns_before": len(customers.columns),
            "columns_after": len(anonymized.columns),
            "columns_removed": ["name", "email"],
            "smallest_group": smallest_group,
        },
    )

    # Closing writes the final entry and releases the log file
    audit.close(
        status="completed",
        details={
            "execution_time": round(time.perf_counter() - started, 3),
            "records_processed": len(customers),
        },
    )
    print("Basic audit trail created and closed.")
    print(f"Smallest group with the same age and income range: {smallest_group}")
    assert smallest_group >= 3
    return anonymized


def audited_function(anonymized, log_dir):
    """Example 2: Using the Audit Function Decorator"""

    # The decorator writes the arguments and the result to the log as text. With a DataFrame as
    # argument, that includes its first and last rows: never pass it raw personal data.
    @audit_function(
        operation_name="model_training_example", log_dir=log_dir, regulations=["GDPR", "CCPA"]
    )
    def train_model(data, model_type="gradient_boosting", **params):
        """Train a machine learning model with audit logging."""
        if model_type != "gradient_boosting":
            raise ValueError(f"Unknown model type: {model_type}")
        print(f"Training {model_type} model with {len(data)} records")
        model = GradientBoostingClassifier(random_state=0, **params)
        accuracy = cross_val_score(model, data[QUASI_IDENTIFIERS], data["repaid"], cv=5).mean()
        return {"model": f"{model_type}_model", "accuracy": round(float(accuracy), 3)}

    # Suppressed values are text, which the model cannot use
    usable = anonymized[anonymized["age"] != "[SUPPRESSED]"].astype(float)
    result = train_model(usable, model_type="gradient_boosting", n_estimators=20, max_depth=2)
    print(f"Model training result: {result}")

    # A failing call is logged too, and its error still reaches the caller
    try:
        train_model(usable, model_type="crystal_ball")
    except ValueError as error:
        print(f"Error during model training: {error}")


def read_logs(log_dir):
    """Example 3: Retrieving and Analyzing Audit Logs"""
    preprocessing_logs = get_audit_logs(operation_name="data_preprocessing_example", log_dir=log_dir)
    print(f"Retrieved {len(preprocessing_logs)} logs for data preprocessing")
    for log in preprocessing_logs:
        print(f"Event: {log['event_type']} - Time: {log['timestamp']}")
    assert [log["event_type"] for log in preprocessing_logs] == [
        "audit_started", "data_access", "data_transformation", "compliance_check", "audit_closed"
    ]
    assert preprocessing_logs[3]["result"] is True

    training_logs = get_audit_logs(operation_name="model_training_example", log_dir=log_dir)
    print(f"\nRetrieved {len(training_logs)} logs for model training (two calls)")
    # Every call has an operation ID and a file of its own. Keep the entries of a call together:
    # sorted by time alone, entries written at the same moment could get mixed up.
    calls = {}
    for log in training_logs:
        calls.setdefault(log["operation_id"], []).append(log)
    for call in sorted(calls.values(), key=lambda logs: logs[0]["timestamp"]):
        print(f"Call {call[0]['operation_id'][:8]}:")
        for log in call:
            print(f"  Event: {log['event_type']} - Time: {log['timestamp']}")
    assert len(calls) == 2
    closed = [log["status"] for log in training_logs if log["event_type"] == "audit_closed"]
    assert sorted(closed) == ["completed", "error"]


def report_on_logs(log_dir, folder):
    """Example 4: Generating Reports from Audit Logs"""
    # All logs of the last day
    yesterday = datetime.datetime.now() - datetime.timedelta(days=1)
    all_logs = get_audit_logs(start_time=yesterday.isoformat(), log_dir=log_dir)

    report_path = ReportGenerator(templates_dir=str(Path(folder) / "templates")).generate_audit_report(
        logs=all_logs,
        output_file=str(Path(folder) / "audit_report.html"),
        title="SecureML Operations Audit Report",
        include_charts=True,
    )
    page = Path(report_path).read_text(encoding="utf-8")
    print(f"Audit report with {len(all_logs)} entries generated: {Path(report_path).name}, "
          f"{len(page) // 1024} KB")
    # It is deleted with the temporary folder. Choose another folder to keep and open it.
    assert "SecureML Operations Audit Report" in page
    assert "crystal_ball" in page and "customer1@example.com" not in page


def main():
    # Entries also go to the console logger by default; the log files are enough here
    logging.getLogger("secureml.audit").propagate = False

    customers = make_customers()
    with tempfile.TemporaryDirectory() as folder:
        # Without log_dir, the logs go to "secureml_audit_logs" in the current folder
        log_dir = str(Path(folder) / "audit_logs")

        print(basic_audit_trail.__doc__)
        anonymized = basic_audit_trail(customers, log_dir)
        print(SEPARATOR)
        print(audited_function.__doc__)
        audited_function(anonymized, log_dir)
        print(SEPARATOR)
        print(read_logs.__doc__)
        read_logs(log_dir)
        print(SEPARATOR)
        print(report_on_logs.__doc__)
        report_on_logs(log_dir, folder)
        print(SEPARATOR)
    print("Audit trail examples complete.")


if __name__ == "__main__":
    main()
