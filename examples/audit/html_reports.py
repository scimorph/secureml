"""
Turn a compliance check and an audit trail into HTML reports with charts and a logo.

A clinic keeps two documents about a data release for its records: what the compliance check
found, and what was done with the data. ReportGenerator writes both as single HTML files, with
the images embedded, so that they can be archived or mailed without extra files.

Run:  python examples/audit/html_reports.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import logging
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw the charts without a window

import matplotlib.pyplot as plt
import pandas as pd
import spacy

from secureml import AuditTrail, ReportGenerator, check_compliance, get_audit_logs
from secureml.compliance import get_nlp_model

CSS = """
body { font-family: "Segoe UI", Arial, sans-serif; max-width: 60em; margin: 2em auto; }
.report-header { display: flex; justify-content: space-between; }
table { border-collapse: collapse; } th, td { padding: 6px; border: 1px solid #ccc; }
.high { color: #b00020; }
.chart-container > img { max-width: 100%; }
"""


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if not spacy.util.is_package("en_core_web_sm"):
        spacy.blank("en").to_disk(folder / "blank_model")
        get_nlp_model(str(folder / "blank_model"))  # cached, so check_compliance uses it too


def make_logo(path):
    """Draw a small PNG. The reports embed a logo as PNG, so do not pass an SVG file."""
    figure = plt.figure(figsize=(2, 0.6))
    figure.text(0.5, 0.5, "Example Clinic", ha="center", va="center", weight="bold", color="teal")
    figure.savefig(path)
    plt.close(figure)


def check_and_log(log_dir):
    """Check a small patient table and record the steps."""
    patients = pd.DataFrame({
        "patient_name": ["Test Person A", "Test Person B", "Test Person C"],
        "phone": ["555-555-0101", "555-555-0102", "555-555-0103"],
        "ward": ["A1", "B2", "A1"],
    })
    audit = AuditTrail("patient_release", log_dir=log_dir, regulations=["HIPAA"])
    audit.log_data_access("patients", list(patients.columns), len(patients), "yearly review")
    result = check_compliance({"data": patients, "data_encrypted": False}, regulation="HIPAA")
    audit.log_compliance_check("release", "HIPAA", not result.has_issues(), result.summary())
    # Text from users ends up in reports. The templates escape it, so markup cannot run.
    audit.log_user_request("access", "user-17", {"comment": "<script>alert('hi')</script>"}, "open")
    audit.close("rejected", {"reason": "identifiers found"})
    return result


def describe(name, path):
    html = Path(path).read_text(encoding="utf-8")
    print(f"{name}: {len(html) // 1024} KB, {html.count('data:image/png;base64,')} embedded images")
    # Everything is inside the file: no links to images or style sheets
    assert 'src="http' not in html and "<link" not in html
    return html


def main():
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the file only

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        prepare_language_model(folder)
        make_logo(folder / "logo.png")
        log_dir = str(folder / "logs")
        result = check_and_log(log_dir)

        # The default templates are written to templates_dir, where you can adapt them. Without
        # templates_dir they are written into the installed package.
        generator = ReportGenerator(templates_dir=str(folder / "templates"), custom_css=CSS)

        compliance = describe("Compliance report", generator.generate_compliance_report(
            result,
            str(folder / "compliance.html"),
            logo_path=str(folder / "logo.png"),
            additional_context={"title": "Patient release 2025"},
        ))
        assert "<h1>Patient release 2025</h1>" in compliance and "Non-compliant" in compliance
        assert all(issue["component"] in compliance for issue in result.issues)
        assert compliance.count("data:image/png") == 2  # logo and chart of severities
        assert '"Segoe UI"' in compliance  # the style sheet arrives unchanged

        logs = get_audit_logs(operation_name="patient_release", log_dir=log_dir)
        audit_report = describe("Audit report", generator.generate_audit_report(
            logs,
            str(folder / "audit.html"),
            title="Patient release: what was done",
            logo_path=str(folder / "logo.png"),
        ))
        assert f"Total Events: {len(logs)}" in audit_report
        assert "<script>" not in audit_report, "text from a user must be escaped"

        plain = describe("Audit report without logo and charts", generator.generate_audit_report(
            logs, str(folder / "plain.html"), include_charts=False
        ))
        assert "data:image/png" not in plain

        print(f"\n{len(result.issues)} compliance issues and {len(logs)} audit events are in the reports:")
        for issue in result.issues:
            print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
        for entry in logs:
            print(f"  {entry['event_type']}")
        print("\nThe reports were written to a temporary folder and are deleted now. Protect real ones:")
        print("they contain user IDs and column names, and HTML files can be edited by anybody.")


if __name__ == "__main__":
    main()
