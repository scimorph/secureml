"""HTML reports from compliance checks and audit trails, in six examples.

1. A compliance report with findings that you enter yourself
2. A compliance report from a check of a dataset
3. An audit report from an audit trail
4. A report with your own logo, title and style
5. One page with both a compliance and an audit report
6. A weekly report with your own template, ready for a scheduler

A report shows what the checks found and what the code logged. It documents your work; it does
not prove that you comply with a law. See examples/audit/ for shorter examples of each part.

Run:  python examples/report_generation_examples.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)

The reports are written to a temporary folder and deleted at the end. To look at them, call
main("reports"), which writes them to the folder "reports".
"""

import base64
import logging
import tempfile
from collections import Counter
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path

import jinja2
import numpy as np
import pandas as pd
import spacy
from markupsafe import Markup
from matplotlib.figure import Figure

from secureml.audit import AuditTrail, get_audit_logs
from secureml.compliance import ComplianceReport, check_compliance, get_nlp_model
from secureml.reporting import ReportGenerator

CUSTOM_CSS = """
body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; max-width: 1200px;
       margin: 0 auto; padding: 20px; background-color: #f9f9f9; }
h1, h2, h3 { color: #2c3e50; }
.report-header { background-color: #1f6391; color: white; padding: 20px; border-radius: 5px;
                 display: flex; justify-content: space-between; }
.report-header h1 { color: white; margin: 0; }
.report-section, .report-summary, .chart-container { background-color: white; padding: 20px;
                                                     margin: 20px 0; border-radius: 5px; }
.high { color: #b03a2e; font-weight: bold; }
.medium { color: #9c640c; font-weight: bold; }
.low { color: #1f6391; font-weight: bold; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: 12px 15px; text-align: left; border-bottom: 1px solid #ddd; }
"""

WEEKLY_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Weekly Activity Report</title><style>{{ css }}</style></head>
<body>
<h1>Weekly Activity Report</h1>
<h2>Summary</h2>
<p>Total events: {{ logs|length }}, {{ min_date }} to {{ max_date }}</p>
{% for title, counts, chart in sections %}
<h2>{{ title }}</h2>
<ul>{% for name, count in counts.items() %}<li>{{ name }}: {{ count }}</li>{% endfor %}</ul>
<img src="data:image/png;base64,{{ chart }}" alt="{{ title }}">
{% endfor %}
<h2>Recent Events</h2>
<table>
<tr><th>Timestamp</th><th>Event Type</th><th>User</th><th>Details</th></tr>
{% for log in logs[:10] %}
<tr><td>{{ log.timestamp }}</td><td>{{ log.event_type }}</td><td>{{ log.user }}</td><td><ul>
{% for key, value in log.items() if key not in ["timestamp", "event_type", "user"] %}
<li><strong>{{ key }}:</strong> {{ value }}</li>
{% endfor %}
</ul></td></tr>
{% endfor %}
</table>
</body>
</html>
"""


def print_header(title):
    """Print a section header with formatting."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def print_result(path):
    page = Path(path).read_text(encoding="utf-8")
    print(f"Report written: {Path(path).name}, {len(page) // 1024 + 1} KB, "
          f"{page.count('data:image/png;base64,')} embedded images")
    return page


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if not spacy.util.is_package("en_core_web_sm"):
        spacy.blank("en").to_disk(folder / "blank_model")
        get_nlp_model(str(folder / "blank_model"))  # cached, so check_compliance uses it too
        print("Note: en_core_web_sm is not installed, so names inside text are not detected.")


def example_basic_compliance_report(generator, folder):
    """Fill a ComplianceReport by hand, for example with the results of an interview."""
    print_header("Example 1: Basic Compliance Report Generation")
    report = ComplianceReport("GDPR")
    report.add_passed_check("Data minimization principle")
    report.add_passed_check("Explicit consent obtained")
    report.add_warning(
        component="Data Storage",
        warning="Data retention period not specified",
        recommendation="Define explicit data retention periods",
    )
    report.add_issue(
        component="Sensitive Data",
        issue="Email addresses not encrypted",
        severity="medium",
        recommendation="Apply encryption to email fields",
    )
    report.add_issue(
        component="Processing",
        issue="No audit trail for data access",
        severity="high",
        recommendation="Implement audit logging for all data access operations",
    )
    print(f"{len(report.passed_checks)} passed checks, {len(report.warnings)} warnings, "
          f"{len(report.issues)} issues")

    page = print_result(generator.generate_compliance_report(
        report=report,
        output_file=str(folder / "basic_compliance_report.html"),
        include_charts=True,  # a chart of the issues by severity
    ))
    assert "Non-compliant" in page and "No audit trail for data access" in page
    return report


def example_compliance_report_from_dataset(generator, folder):
    """Let check_compliance fill the report."""
    print_header("Example 2: Compliance Report from Dataset")
    data = pd.DataFrame({
        "name": ["Test Person A", "Test Person B", "Test Person C", "Test Person D"],
        "age": [34, 29, 42, 35],
        "email": ["a@example.com", "b@example.com", "c@example.com", "d@example.com"],
        "phone": ["555-555-0101", "555-555-0102", "555-555-0103", "555-555-0104"],
        "ssn": ["000-00-0001", "000-00-0002", "000-00-0003", "000-00-0004"],
        "medical_condition": ["Diabetes", "None", "Hypertension", "Asthma"],
        "income": [65000, 72000, 58000, 93000],
    })
    print(data.to_string(index=False))

    # Text is only read in a random sample of rows, so make max_samples large enough
    report = check_compliance(data=data, regulation="GDPR", max_samples=len(data))
    print(f"\n{len(report.passed_checks)} passed checks, {len(report.warnings)} warnings, "
          f"{len(report.issues)} issues")
    for issue in report.issues:
        print(f"- {issue['component']}: {issue['issue']}")
    # The check knows column names and text patterns, not their meaning
    named = report.issues[0]["issue"]
    print("The GDPR check " + ("names" if "medical_condition" in named else "does not name")
          + " medical_condition, which is health data. Always look at the columns yourself.")

    page = print_result(generator.generate_compliance_report(
        report=report,
        output_file=str(folder / "dataset_compliance_report.html"),
    ))
    assert report.has_issues() and "email" in named
    assert "a@example.com" not in page, "a report should name columns, not repeat the data"


def example_audit_report(generator, folder):
    """Log the steps of a (made up) training and report them."""
    print_header("Example 3: Audit Report Generation")
    log_dir = str(folder / "audit_logs")
    audit = AuditTrail(
        operation_name="model_training",
        log_dir=log_dir,
        regulations=["GDPR", "HIPAA"],
        context={"purpose_of_model": "disease_prediction"},  # added to every entry
    )
    audit.log_data_access(
        dataset_name="patient_data",
        columns_accessed=["age", "gender", "blood_pressure", "cholesterol"],
        num_records=1000,
        purpose="Training disease prediction model",
        user="data_scientist_1",
    )
    # The figures below are invented. In real code, log what the step before has really done.
    audit.log_data_transformation(
        transformation_type="anonymization",
        input_data="patient_data",
        output_data="patient_data_k5",
        parameters={"method": "k-anonymity", "k": 5},
    )
    audit.log_model_training(
        model_type="RandomForest",
        dataset_name="patient_data_k5",
        parameters={"n_estimators": 100, "max_depth": 10},
        metrics={"accuracy": 0.85, "auc": 0.91, "f1": 0.87},
        privacy_parameters={"k": 5},
    )
    audit.log_compliance_check(
        check_type="data_protection",
        regulation="GDPR",
        result=True,
        details={"check": "Data minimization"},
    )
    audit.close()

    logs = get_audit_logs(operation_id=audit.operation_id, log_dir=log_dir)
    print(f"Retrieved {len(logs)} audit log entries")
    page = print_result(generator.generate_audit_report(
        logs=logs,
        output_file=str(folder / "audit_report.html"),
        title="Model Training Audit Report",
        include_charts=True,  # a chart of the events by type
    ))
    assert len(logs) == 6 and "Total Events: 6" in page
    assert "Relevant Regulations: GDPR, HIPAA" in page  # taken from the audit trail
    return logs


def example_customized_report(compliance_report, folder):
    """Use your own logo, title and style sheet."""
    print_header("Example 4: Customized Report with Logo and CSS")
    logo_path = folder / "logo.png"
    logo = Figure(figsize=(3, 0.8))
    logo.text(0.5, 0.5, "Example Corp", fontsize=20, ha="center", va="center", color="#1f6391")
    logo.savefig(logo_path)

    generator = ReportGenerator(templates_dir=str(folder / "templates"), custom_css=CUSTOM_CSS)
    page = print_result(generator.generate_compliance_report(
        report=compliance_report,
        output_file=str(folder / "customized_compliance_report.html"),
        logo_path=str(logo_path),
        # All entries reach the template, but the default template only shows "title". To show
        # others, such as a department, change the template: see audit/custom_templates.py.
        additional_context={"title": "Customer Behavior Analysis, Data Science Team"},
    ))
    assert "<h1>Customer Behavior Analysis, Data Science Team</h1>" in page
    assert "#b03a2e" in page and page.count("data:image/png;base64,") == 2


def example_combined_report(generator, compliance_report, audit_logs, folder):
    """Put a compliance and an audit report on one page."""
    print_header("Example 5: Combined Compliance and Audit Report")
    compliance_file = folder / "part_compliance.html"
    audit_file = folder / "part_audit.html"
    generator.generate_compliance_report(compliance_report, str(compliance_file))
    generator.generate_audit_report(audit_logs, str(audit_file), title="ML Operation Audit Trail")

    # Take the body of each page (simple approach). The values in it are already escaped.
    bodies = []
    for part in (compliance_file, audit_file):
        content = part.read_text(encoding="utf-8")
        bodies.append(content.split("<body>")[1].split("</body>")[0])
        part.unlink()

    combined_file = folder / "combined_report.html"
    combined_file.write_text(f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Combined Compliance and Audit Report</title>
<style>{CUSTOM_CSS}</style></head>
<body>
<p>Generated on {datetime.now():%Y-%m-%d %H:%M:%S}</p>
{bodies[0]}
<hr>
{bodies[1]}
</body>
</html>
""", encoding="utf-8")
    page = print_result(combined_file)
    assert "No audit trail for data access" in page and "ML Operation Audit Trail" in page


def simulate_week(now):
    """Invent the audit logs of a week. In real use: get_audit_logs(start_time=..., log_dir=...)."""
    rng = np.random.default_rng(0)
    details = {
        "data_access": {"dataset_name": "customer_data", "purpose": "Daily model retraining"},
        "model_training": {"model_type": "GradientBoosting", "dataset_name": "customer_data"},
        "model_inference": {"model_id": "daily_model", "input_data": "new_customers"},
        "data_transformation": {"transformation_type": "normalization", "input_data": "raw"},
    }
    logs = []
    for days_ago in range(7):
        for _ in range(rng.integers(3, 11)):
            event_type = str(rng.choice(list(details)))
            time = now - timedelta(days=days_ago, minutes=int(rng.integers(0, 600)))
            logs.append({
                "event_type": event_type,
                "timestamp": time.isoformat(timespec="seconds"),
                "operation_name": "daily_ml_operations",
                "user": f"user_{rng.integers(1, 6)}",
                **details[event_type],
            })
    return logs


def bar_chart(counts, title, color):
    """Draw a bar chart and return it as text that fits into an HTML page."""
    figure = Figure(figsize=(8, 4), layout="constrained")
    axes = figure.subplots()
    axes.bar(list(counts), list(counts.values()), color=color)
    axes.set(title=title, ylabel="Events")
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def generate_weekly_report(logs, folder):
    """The function that a scheduler would run once a week."""
    logs = sorted(logs, key=lambda log: log["timestamp"], reverse=True)
    min_date, max_date = logs[-1]["timestamp"][:10], logs[0]["timestamp"][:10]
    by_type = dict(Counter(log["event_type"] for log in logs))
    by_user = dict(sorted(Counter(log["user"] for log in logs).items()))

    # autoescape turns "<" in a value into text. Without it, a logged value could add a script.
    template = jinja2.Environment(autoescape=True).from_string(WEEKLY_TEMPLATE)
    page = template.render(
        css=Markup(CUSTOM_CSS),  # our own text, so not escaped
        logs=logs,
        min_date=min_date,
        max_date=max_date,
        sections=[
            ("Events by Type", by_type, bar_chart(by_type, "Events by Type", "skyblue")),
            ("Activity by User", by_user, bar_chart(by_user, "Activity by User", "lightgreen")),
        ],
    )
    path = folder / f"weekly_report_{min_date}_to_{max_date}.html"
    path.write_text(page, encoding="utf-8")
    return path


def example_scheduled_reporting(folder):
    """Demonstrate a function for scheduled report generation."""
    print_header("Example 6: Scheduled Report Generation")
    logs = simulate_week(datetime.now())
    logs[0]["user"] = "<script>alert(1)</script>"  # a hostile entry
    print(f"Created {len(logs)} simulated audit logs across 7 days")
    page = print_result(generate_weekly_report(logs, folder))
    assert f"Total events: {len(logs)}" in page and "<script>" not in page

    print("\nTo generate a report on a schedule, put such a function into a script of its own:")
    print("1. Linux/Mac: cron, for example every Sunday at midnight:")
    print("   0 0 * * 0 python /path/to/generate_weekly_report.py")
    print("2. Windows: Task Scheduler.")
    print("3. For more complex workflows, consider Apache Airflow or similar tools.")


def main(output_folder=None):
    print("SecureML Report Generation Examples")
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the file only

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(output_folder or temporary)
        folder.mkdir(parents=True, exist_ok=True)
        prepare_language_model(Path(temporary))
        # The default templates are written to templates_dir and can be changed there
        generator = ReportGenerator(templates_dir=str(folder / "templates"))

        compliance_report = example_basic_compliance_report(generator, folder)
        example_compliance_report_from_dataset(generator, folder)
        audit_logs = example_audit_report(generator, folder)
        example_customized_report(compliance_report, folder)
        example_combined_report(generator, compliance_report, audit_logs, folder)
        example_scheduled_reporting(folder)
        assert len(list(folder.glob("*.html"))) >= 6

    print("\nAll report generation examples completed.")


if __name__ == "__main__":
    main()
