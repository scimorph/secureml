"""Regression tests for ComplianceAuditor problems found by the examples, on the real code."""

import pytest

from conftest import load_unpatched

compliance = load_unpatched("secureml.compliance")


@pytest.mark.parametrize("supported", [True, False])
def test_model_audit_does_not_report_on_a_dataset(tmp_path, supported):
    """The report said 'No personal data identified in dataset columns', without any dataset."""
    auditor = compliance.ComplianceAuditor(regulation="GDPR", log_dir=str(tmp_path))
    report = auditor.audit_model({"supports_forget_request": supported}, model_name="model")

    assert report.warnings == []
    assert [issue["component"] for issue in report.issues] == ([] if supported else ["Model"])
    assert report.passed_checks == (["Model supports 'right to be forgotten'"] if supported else [])


def test_model_audit_says_if_nothing_was_checked(tmp_path):
    """There are no HIPAA checks for models, but the report listed passed checks."""
    auditor = compliance.ComplianceAuditor(regulation="HIPAA", log_dir=str(tmp_path))
    report = auditor.audit_model({"model_type": "tree"}, model_name="model")

    assert report.passed_checks == []
    assert "not checked" in report.warnings[0]["warning"]
