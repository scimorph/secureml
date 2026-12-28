"""
Write audit reports in the layout of your own organization.

A museum's data protection officer wants a one-page audit report with a file number, a place for
a signature and only the columns that matter to the board. ReportGenerator renders Jinja2
templates from templates_dir, so the example puts its own audit_report.html and style sheet
there. It also shows a base layout that templates share, extra values and filters, a different
style for one report, and how to notice misspelled names in a template.

Run:  python examples/audit/custom_templates.py
"""

import datetime
import logging
import tempfile
from pathlib import Path

import jinja2

from secureml import AuditTrail, ReportGenerator, get_audit_logs

# Templates can share a layout. {{ css }} is the style sheet that the generator inserts.
LAYOUT = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>{{ title }}</title><style>{{ css }}</style></head>
<body>
<h1>{{ title }}</h1>
{% block content %}{% endblock %}
<p class="signature">Checked by {{ officer }}, date and signature: ____________________</p>
</body>
</html>
"""

# The name audit_report.html is fixed, compliance_report.html is the one for compliance reports.
# The generator passes logs, title, metadata, css, charts, generation_time and additional_context.
AUDIT_TEMPLATE = """{% extends "layout.html" %}
{% block content %}
<p>File {{ file_number }}, operation {{ metadata.operation }}, {{ logs|length }} log entries</p>
<table>
<tr><th>Time</th><th>What</th><th>Records</th><th>Purpose</th></tr>
{% for entry in logs if entry.event_type == "data_access" %}
<tr><td>{{ entry.timestamp|clock }}</td><td>{{ entry.dataset_name }}: {{ entry.columns_accessed|join(", ") }}</td>
<td>{{ entry.num_records }}</td><td>{{ entry.purpose }}</td></tr>
{% endfor %}
</table>
{% endblock %}
"""

STYLE = """
body { font-family: Georgia, "Times New Roman", serif; max-width: 45em; margin: auto; }
h1::before { content: "\u25a0 "; color: darkred; }
td, th { border-bottom: 1px solid silver; padding: 4px 12px; text-align: left; }
.signature { margin-top: 4em; }
"""
PRINT_STYLE = "body { font: 11pt serif; color: black; } @page { size: A4; margin: 2cm; }"


def clock(timestamp):
    """Template filter: show '14:05' instead of '2025-03-01T14:05:09.123456'."""
    return datetime.datetime.fromisoformat(timestamp).strftime("%H:%M")


def make_generator(templates_dir, custom_css=None):
    generator = ReportGenerator(templates_dir=str(templates_dir), custom_css=custom_css)
    # jinja_env is a normal Jinja2 environment. By default, an unknown name in a template becomes
    # empty text. In an audit report, a gap that nobody notices is worse than an error.
    generator.jinja_env.undefined = jinja2.StrictUndefined
    generator.jinja_env.filters["clock"] = clock
    return generator


def record_visitor_statistics(log_dir):
    audit = AuditTrail("visitor_statistics", log_dir=log_dir)
    audit.log_data_access("ticket sales", ["day", "ticket_type"], 1840, "opening hours for summer")
    audit.log_data_access("newsletter", ["postcode"], 312, "where to put <posters> & flyers")
    audit.close()
    return get_audit_logs(operation_name="visitor_statistics", log_dir=log_dir)


def main():
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the file only

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        logs = record_visitor_statistics(str(folder / "logs"))

        # Put your own files there before you create the generator. It adds default files for
        # the names that are missing, but never overwrites yours.
        templates = folder / "templates"
        templates.mkdir()
        (templates / "layout.html").write_text(LAYOUT, encoding="utf-8")
        (templates / "audit_report.html").write_text(AUDIT_TEMPLATE, encoding="utf-8")
        (templates / "report_style.css").write_text(STYLE, encoding="utf-8")
        generator = make_generator(templates)
        assert (templates / "audit_report.html").read_text(encoding="utf-8") == AUDIT_TEMPLATE
        print("Files in templates_dir:", ", ".join(sorted(path.name for path in templates.iterdir())))

        values = {"file_number": "DP-2025-014", "officer": "R. Example"}
        path = generator.generate_audit_report(
            logs, str(folder / "report.html"), title="Use of visitor data", additional_context=values
        )
        html = Path(path).read_text(encoding="utf-8")
        body = html[html.index("<body>"):]
        print("\nBody of the report:\n" + "\n".join(line for line in body.splitlines() if line.strip()))
        assert "File DP-2025-014" in html and "R. Example" in html
        assert html.count("<tr><td>") == 2, "one row per data access"
        assert STYLE.strip() in html, "the style sheet was changed"
        # Values from the log are escaped in your templates too, unless you use the |safe filter
        assert "&lt;posters&gt; &amp; flyers" in html and "<posters>" not in html

        # custom_css replaces report_style.css, here for a version to print
        printed = make_generator(templates, custom_css=PRINT_STYLE).generate_audit_report(
            logs, str(folder / "print.html"), title="Use of visitor data", additional_context=values
        )
        html = Path(printed).read_text(encoding="utf-8")
        assert PRINT_STYLE in html and "Georgia" not in html
        print("\nPrint version: same content, custom_css instead of report_style.css")

        # The officer's name is missing: StrictUndefined stops the report
        try:
            generator.generate_audit_report(
                logs, str(folder / "gap.html"), additional_context={"file_number": "DP-2025-015"}
            )
        except jinja2.UndefinedError as error:
            print(f"Missing value: {error}")
            assert "officer" in str(error) and not (folder / "gap.html").exists()
        else:
            raise AssertionError("a report with a gap was written")

    print("\nThis layout leaves out log entries that are not data access. Keep the log files as well:")
    print("the report is a summary, not the evidence. Only use templates from people you trust.")


if __name__ == "__main__":
    main()
