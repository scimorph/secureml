"""
Write compliance and audit reports as PDF, or as HTML if PDF is not available here.

A file name that ends in .pdf is all it takes, but PDF output needs WeasyPrint, a Python
package that also uses system libraries (Pango and GObject). The example shows how a program can
tell which of the two is missing and fall back to HTML instead of failing.

Run:  python examples/audit/pdf_reports.py
Optional: pip install "secureml[pdf]", and the libraries described at
https://doc.courtbouillon.org/weasyprint/stable/first_steps.html#installation
"""

import logging
import tempfile
from pathlib import Path

from secureml import AuditTrail, ReportGenerator, get_audit_logs
from secureml.compliance import ComplianceReport

# Reports are pages: small margins and page numbers make them readable on paper
PRINT_CSS = """
@page { size: A4; margin: 15mm; @bottom-right { content: "Page " counter(page) " of " counter(pages); } }
body { font-family: sans-serif; font-size: 10pt; }
table { border-collapse: collapse; width: 100%; } th, td { padding: 4px; border: 1px solid #ccc; }
tr { break-inside: avoid; }
.high { color: #b00020; }
.chart-container img { max-width: 100%; }
"""


def pdf_problem():
    """Explain why PDF output does not work here, or return None if it does."""
    try:
        import weasyprint  # noqa: F401
    except ImportError:
        return 'WeasyPrint is not installed. Install it with: pip install "secureml[pdf]"'
    except OSError as error:  # The package is there, but Pango or GObject is not
        return f"WeasyPrint does not find its system libraries: {str(error).splitlines()[0][:90]}"
    return None


def make_report():
    """A result to print. Normally it comes from check_compliance."""
    report = ComplianceReport("GDPR")
    report.add_issue("Column: email", "Contact data without a legal basis", "high", "Remove the column")
    report.add_warning("Retention", "No retention period is set", "Decide when the data is deleted")
    report.add_passed_check("Access to the data is restricted")
    return report


def make_logs(log_dir):
    audit = AuditTrail("customer_export", log_dir=log_dir, regulations=["GDPR"])
    for table in ("customers", "orders", "invoices"):
        audit.log_data_access(table, ["city", "amount"], 250, purpose="yearly statistics")
    audit.close()
    return get_audit_logs(operation_id=audit.operation_id, log_dir=log_dir)


def main():
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the file only
    logging.getLogger("fontTools").setLevel(logging.ERROR)

    problem = pdf_problem()
    if problem:
        print(f"PDF output is not available here.\n  {problem}")
        print("  The reports are written as HTML instead. A browser can print them to PDF.\n")
    extension = "html" if problem else "pdf"

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        generator = ReportGenerator(templates_dir=str(folder / "templates"), custom_css=PRINT_CSS)
        files = [
            generator.generate_compliance_report(make_report(), str(folder / f"compliance.{extension}")),
            generator.generate_audit_report(
                make_logs(str(folder / "logs")), str(folder / f"audit.{extension}"), title="Export of customers"
            ),
        ]
        for file in map(Path, files):
            content = file.read_bytes()
            print(f"{file.name}: {len(content) // 1024} KB, starts with {content.strip()[:8]!r}")
            assert content.strip().startswith(b"<!DOCTYPE" if problem else b"%PDF-")

    print("\nThe files were in a temporary folder and are deleted now. A report looks final, but it can be")
    print("edited like any other file. Sign it if others have to rely on it.")


if __name__ == "__main__":
    main()
