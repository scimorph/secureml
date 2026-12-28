"""Regression tests for report problems found while writing the examples."""

import subprocess
import sys
import types
from pathlib import Path

from matplotlib.axes import Axes
import pytest

from conftest import load_unpatched

ComplianceReport = load_unpatched("secureml.compliance").ComplianceReport
reporting = load_unpatched("secureml.reporting")
ReportGenerator = reporting.ReportGenerator


@pytest.fixture
def report():
    result = ComplianceReport("GDPR")
    result.add_issue("Model", "No deletion", "medium", "Add it")
    return result


def make_html(tmp_path, report, custom_css=None, **options):
    generator = ReportGenerator(templates_dir=str(tmp_path / "templates"), custom_css=custom_css)
    path = generator.generate_compliance_report(report, str(tmp_path / "report.html"), **options)
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_reports_without_charts(tmp_path, report):
    assert "data:image" not in make_html(tmp_path, report, include_charts=False)
    generator = ReportGenerator(templates_dir=str(tmp_path / "templates"))
    path = generator.generate_audit_report([], str(tmp_path / "audit.html"), include_charts=False)
    with open(path, encoding="utf-8") as f:
        assert "Total Events: 0" in f.read()


def test_default_templates_belong_to_the_package(tmp_path, report, monkeypatch):
    # They used to be written into the installed package, which can be read-only
    package = Path(reporting.DEFAULT_TEMPLATES_DIR)
    assert all((package / name).is_file() for name in reporting.DEFAULT_TEMPLATES)

    def no_copy(*args):
        raise AssertionError("the package must not be changed")

    with monkeypatch.context() as patch:
        patch.setattr(reporting.shutil, "copyfile", no_copy)
        path = ReportGenerator().generate_compliance_report(report, str(tmp_path / "report.html"))
    assert "No deletion" in Path(path).read_text(encoding="utf-8")


def test_own_templates_are_kept_and_missing_ones_are_copied(tmp_path):
    (tmp_path / "audit_report.html").write_text("mine", encoding="utf-8")
    ReportGenerator(templates_dir=str(tmp_path))
    assert (tmp_path / "audit_report.html").read_text(encoding="utf-8") == "mine"
    for name in ("compliance_report.html", "report_style.css"):
        assert (tmp_path / name).read_bytes() == (Path(reporting.DEFAULT_TEMPLATES_DIR) / name).read_bytes()


def test_custom_css_is_not_escaped_but_content_is(tmp_path, report):
    report.add_issue("Data", "<script>alert(1)</script>", "low", "Remove it")
    html = make_html(tmp_path, report, custom_css='main > p { font-family: "Segoe UI"; }')
    assert 'main > p { font-family: "Segoe UI"; }' in html
    assert "<script>" not in html


def test_compliance_report_shows_the_title(tmp_path, report):
    assert "<h1>Yearly review</h1>" in make_html(tmp_path, report, additional_context={"title": "Yearly review"})
    assert "<h1>Compliance Report</h1>" in make_html(tmp_path, report)


def test_severity_keeps_its_color(tmp_path, report, monkeypatch):
    used = {}
    monkeypatch.setattr(Axes, "pie", lambda self, sizes, **options: used.update(options))
    make_html(tmp_path, report)
    assert used["colors"] == ["#fd7e14"]


def test_pdf_leaves_an_html_report_of_the_same_name_alone(tmp_path, report, monkeypatch):
    class HTML:
        def __init__(self, *args, **options):
            pass

        def write_pdf(self, path):
            with open(path, "wb") as f:
                f.write(b"%PDF-")

    monkeypatch.setitem(sys.modules, "weasyprint", types.SimpleNamespace(HTML=HTML))
    before = make_html(tmp_path, report)
    generator = ReportGenerator(templates_dir=str(tmp_path / "templates"))
    generator.generate_compliance_report(report, str(tmp_path / "report.pdf"))
    assert (tmp_path / "report.html").read_text(encoding="utf-8") == before
    assert (tmp_path / "report.pdf").read_bytes() == b"%PDF-"


def test_custom_style_sheet_is_read_as_utf8_on_every_platform(tmp_path):
    # Without UTF-8 mode, Windows reads text files in the encoding of its language settings
    (tmp_path / "report_style.css").write_text('h1::before { content: "\u2713"; }', encoding="utf-8")
    code = (
        "import sys;"
        "from secureml.reporting import ReportGenerator;"
        "print(ascii(ReportGenerator(templates_dir=sys.argv[1])._get_css()))"
    )
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", code, str(tmp_path)], capture_output=True, text=True, check=True
    )
    assert "\\u2713" in result.stdout


def test_charts_need_no_window_system(tmp_path, report, monkeypatch):
    # pyplot used the window backend of the machine, which fails on servers without a display
    def no_display(*args, **kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr("matplotlib.pyplot.figure", no_display)
    assert "data:image/png" in make_html(tmp_path, report)
    generator = ReportGenerator(templates_dir=str(tmp_path / "templates"))
    path = generator.generate_audit_report([{"event_type": "x"}], str(tmp_path / "audit.html"))
    with open(path, encoding="utf-8") as f:
        assert "data:image/png" in f.read()
