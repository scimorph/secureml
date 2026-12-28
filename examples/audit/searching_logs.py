"""
Search audit logs by operation, name and time.

A data protection officer has to answer three questions about a company that audits its
data jobs: which jobs touched the customer table, what happened in one particular
run, and what happened in a given period.

Run it with:
    python examples/audit/searching_logs.py

No optional extras are needed.
"""

import logging
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

from secureml import AuditTrail, get_audit_logs


def nightly_export(log_dir, rows):
    """A job that exports customers. Returns the ID of this run."""
    audit = AuditTrail("export", log_dir=log_dir, regulations=["GDPR"])
    audit.log_data_access("customers", ["city", "plan"], rows, purpose="weekly statistics", user="job_export")
    audit.close()
    return audit.operation_id


def train_model(log_dir):
    """A job that fails after it has read the data."""
    audit = AuditTrail("train_churn_model", log_dir=log_dir, regulations=["GDPR"])
    audit.log_data_access("customers", ["plan", "churned"], 1200, purpose="churn model", user="analyst_12")
    audit.log_error("ValueError", "column churned has only one value")
    audit.close("error")
    return audit.operation_id


def clean_logs(log_dir):
    audit = AuditTrail("cleanup", log_dir=log_dir)
    audit.log_event("files_removed", {"count": 3})
    audit.close()
    return audit.operation_id


def summary(events):
    return ", ".join(f"{count} {name}" for name, count in sorted(Counter(e["operation_name"] for e in events).items()))


def search(log_dir):
    first_export = nightly_export(log_dir, rows=1100)
    training = train_model(log_dir)
    time.sleep(0.2)  # So that the period below has a clear start
    period_start = datetime.now()
    time.sleep(0.2)
    second_export = nightly_export(log_dir, rows=1200)
    clean_logs(log_dir)

    everything = get_audit_logs(log_dir=log_dir)
    print(f"All events per operation: {summary(everything)}")
    assert len(everything) == 3 + 4 + 3 + 3

    print("\n1. By name: every run of a job")
    exports = get_audit_logs(operation_name="export", log_dir=log_dir)
    print(f"  export: {len(exports)} events in {len({e['operation_id'] for e in exports})} runs")
    assert {e["operation_id"] for e in exports} == {first_export, second_export}
    # The whole name has to match
    assert get_audit_logs(operation_name="train", log_dir=log_dir) == []
    print("  train: 0 events, as the job is called train_churn_model")

    print("\n2. By ID: one run")
    for event in get_audit_logs(operation_id=training, log_dir=log_dir):
        print(f"  {event['event_type']}: {event.get('message') or event.get('status') or event.get('purpose', '')}")

    print("\n3. By time: from the start of the period until now")
    # Times are in ISO format, and both ends are included
    recent = get_audit_logs(start_time=period_start.isoformat(), log_dir=log_dir)
    earlier = get_audit_logs(end_time=period_start.isoformat(), log_dir=log_dir)
    print(f"  after:  {summary(recent)}")
    print(f"  before: {summary(earlier)}")
    assert len(recent) == 6 and len(earlier) == 7
    # A time without an offset is local time. A time with an offset is converted.
    in_utc = period_start.astimezone(timezone.utc).isoformat()
    assert get_audit_logs(start_time=in_utc, log_dir=log_dir) == recent
    print("  the same time in UTC gives the same events")

    # A date alone means midnight at its start. To include a whole day, end at the next day.
    first = min(everything, key=lambda e: e["timestamp"])
    today = first["timestamp"][:10]
    next_day = (datetime.fromisoformat(today) + timedelta(days=1)).date().isoformat()
    until_today = get_audit_logs(end_time=today, log_dir=log_dir)
    print(f"  end_time='{today}': {len(until_today)} events")
    print(f"  start_time='{today}', end_time='{next_day}': the whole day")
    assert until_today == []
    assert first in get_audit_logs(start_time=today, end_time=next_day, log_dir=log_dir)

    print("\n4. Combined filters, and conditions of your own")
    late_exports = get_audit_logs(operation_name="export", start_time=period_start.isoformat(), log_dir=log_dir)
    assert {e["operation_id"] for e in late_exports} == {second_export}
    print(f"  exports in the period: {len({e['operation_id'] for e in late_exports})}")
    # The result is a list of dictionaries, ordered by file and not by time
    accesses = [e for e in everything if e["event_type"] == "data_access" and e["dataset_name"] == "customers"]
    print("  who read the customer table:")
    for event in sorted(accesses, key=lambda e: e["timestamp"]):
        print(f"    {event['user']}: {event['num_records']} records for {event['purpose']}")
    assert len(accesses) == 3
    failed = {e["operation_name"] for e in everything if e["event_type"] == "audit_closed" and e["status"] == "error"}
    print(f"  failed jobs: {', '.join(failed)}")
    assert failed == {"train_churn_model"}

    print("\nThe search only finds what the jobs logged: a job without an audit trail leaves no trace.")
    print("A wrong log_dir also gives an empty list, not an error:")
    assert get_audit_logs(log_dir=log_dir + "_typo") == []
    print("  0 events, so do not take an empty result as proof that nothing happened.")


def main():
    # Audit events also go to the console logger. Keep them in the files only.
    logging.getLogger("secureml.audit").propagate = False
    with tempfile.TemporaryDirectory() as log_dir:
        search(log_dir)


if __name__ == "__main__":
    main()
