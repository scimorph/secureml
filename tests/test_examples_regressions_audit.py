"""Regression tests for audit trail problems found while writing the examples."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from secureml.audit import AuditTrail, get_audit_logs


def test_entries_containing_the_log_separator_are_returned(tmp_path):
    audit = AuditTrail("training", log_dir=str(tmp_path))
    audit.log_error("ValueError", "Step 2 - income is missing")
    audit.close()

    logs = get_audit_logs(log_dir=str(tmp_path))

    assert [e["event_type"] for e in logs] == ["audit_started", "error", "audit_closed"]
    assert logs[1]["message"] == "Step 2 - income is missing"


def test_numpy_values_can_be_logged(tmp_path):
    audit = AuditTrail("training", log_dir=str(tmp_path))
    audit.log_data_access("loans", ["income"], np.int64(12), "training")
    audit.log_compliance_check("size", "GDPR", np.bool_(True), {"counts": np.array([1, 2])})
    audit.close()

    logs = get_audit_logs(log_dir=str(tmp_path))

    assert logs[1]["num_records"] == 12
    assert logs[2]["result"] is True
    assert logs[2]["details"] == {"counts": [1, 2]}


def test_operation_name_filter_does_not_match_longer_names(tmp_path):
    for name in ("train", "train_model"):
        AuditTrail(name, log_dir=str(tmp_path)).close()

    logs = get_audit_logs(operation_name="train", log_dir=str(tmp_path))

    assert {e["operation_name"] for e in logs} == {"train"}


def test_time_filters_accept_every_iso_form(tmp_path):
    AuditTrail("training", log_dir=str(tmp_path)).close()
    event = datetime.fromisoformat(get_audit_logs(log_dir=str(tmp_path))[0]["timestamp"])
    hour = timedelta(hours=1)
    other_zone = timezone(timedelta(hours=9))

    for form in (
        lambda t: t.isoformat(),
        lambda t: t.isoformat(sep=" "),
        lambda t: t.astimezone(timezone.utc).isoformat(),
        lambda t: t.astimezone(other_zone).isoformat(),
        lambda t: t,
    ):
        before, after = form(event - hour), form(event + hour)
        assert len(get_audit_logs(start_time=before, end_time=after, log_dir=str(tmp_path))) == 2
        assert get_audit_logs(start_time=after, log_dir=str(tmp_path)) == []
        assert get_audit_logs(end_time=before, log_dir=str(tmp_path)) == []

    with pytest.raises(ValueError):
        get_audit_logs(start_time="yesterday", log_dir=str(tmp_path))
