"""Check a data set for GDPR and HIPAA problems from the command line.

A clinic wants to train a model on its appointments. Before that, a script runs

    secureml compliance check INPUT --regulation ... --metadata ... --model-config ...

on the raw export and on a reduced one. The example shows the summary on the screen, metadata as
JSON and as YAML, the report as JSON for scripts and as HTML and PDF for people, and how a script
can stop when there are findings.

Run it from any folder:

    python examples/cli/check_compliance.py

Optional: the PDF report needs WeasyPrint and its system libraries. Finding names of people and
places in text needs the spaCy model: python -m spacy download en_core_web_sm
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import yaml

# Without en_core_web_sm the library would download it. This runs the same command with an empty
# language model instead: get_nlp_model remembers the first model it loads.
OFFLINE_LAUNCHER = """
import sys
from secureml.compliance import get_nlp_model
get_nlp_model(sys.argv.pop(1))
from secureml.cli import cli
cli(prog_name="secureml")
"""


def make_appointments(n=80, seed=5):
    """Invent appointments. There are at most 100 rows because the command samples 100 for text."""
    rng = np.random.default_rng(seed)
    notes = ["routine visit"] * n
    notes[4] = "send results to patient4@example.com"
    return pd.DataFrame(
        {
            "patient_name": [f"Patient {i}" for i in range(n)],
            "phone": [f"555-555-{i:04d}" for i in range(n)],
            "notes": notes,
            "waiting_minutes": rng.integers(0, 60, n),
            "missed": rng.integers(0, 2, n),
        }
    )


def make_command(folder):
    """Get a function that runs `secureml compliance check` and prints what one would type."""
    if spacy.util.is_package("en_core_web_sm"):
        # -W: Python warns about -m because importing secureml already imports secureml.cli
        start = [sys.executable, "-W", "ignore", "-m", "secureml.cli"]
    else:
        print("Note: en_core_web_sm is not installed, so names in text are not detected.\n")
        spacy.blank("en").to_disk(folder / "blank_model")
        start = [sys.executable, "-W", "ignore", "-c", OFFLINE_LAUNCHER, str(folder / "blank_model")]

    def check(*args):
        print("$ secureml compliance check " + " ".join(args))
        command = [*start, "compliance", "check", *args]
        return subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=120)

    return check


def main():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        check = make_command(folder)

        raw = make_appointments()
        raw.to_csv(folder / "raw.csv", index=False)
        raw[["waiting_minutes", "missed"]].to_csv(folder / "reduced.csv", index=False)

        # Metadata and model configuration are statements by whoever writes these files. The
        # command reads them, but cannot verify them. JSON and YAML both work.
        (folder / "raw_meta.json").write_text(json.dumps({"data_encrypted": False}))
        (folder / "reduced_meta.yaml").write_text(
            yaml.safe_dump({"consent_obtained": True, "consent_date": "2025-03-01", "data_storage_location": "EU"})
        )
        (folder / "model.json").write_text(json.dumps({"model_type": "classifier", "supports_forget_request": True}))

        # 1. Without --output, a summary is printed
        result = check("raw.csv", "--regulation", "HIPAA", "--metadata", "raw_meta.json")
        assert result.returncode == 0, result.stderr
        print(result.stdout)
        for expected in ("patient_name", "phone", "possible email", "not encrypted", "de-identification method"):
            assert expected in result.stdout, f"{expected} was not reported"

        # 2. JSON, for scripts. The exit code is 0 even if there are issues, so read the report.
        for name, metadata in [("raw", "raw_meta.json"), ("reduced", "reduced_meta.yaml")]:
            result = check(
                f"{name}.csv", "--regulation", "GDPR", "--metadata", metadata,
                "--model-config", "model.json", "--output", f"{name}.json", "--format", "json",
            )  # fmt: skip
            assert result.returncode == 0, result.stderr
            report = json.loads((folder / f"{name}.json").read_text())
            print(f"  {report['issues_count']} issues, {report['warnings_count']} warnings")
            for finding in report["issues"]:
                print(f"  [{finding['severity']}] {finding['issue']}")
            for finding in report["warnings"]:
                print(f"  [warning] {finding['warning']}")
            go_on = not report["issues"] and not report["warnings"]
            print(f"  -> the pipeline {'continues' if go_on else 'stops'}\n")
            assert go_on == (name == "reduced")

        # 3. HTML and PDF, for people
        options = ["raw.csv", "--regulation", "GDPR", "--output"]
        result = check(*options, "report.html", "--format", "html")
        assert result.returncode == 0, result.stderr
        html = (folder / "report.html").read_text(encoding="utf-8")
        assert "patient_name" in html and "Non-compliant" in html
        print(f"  report.html: {len(html) // 1000} kB, names the affected columns\n")

        result = check(*options, "report.pdf", "--format", "pdf")
        if result.returncode == 0:
            assert (folder / "report.pdf").read_bytes().startswith(b"%PDF")
            print("  report.pdf was written\n")
        else:
            assert "weasyprint" in result.stderr.lower(), result.stderr
            print("  No PDF: WeasyPrint or its system libraries are missing. Use the HTML report.\n")

    print("The command looks for known column names, patterns in text and metadata fields. A report")
    print("without findings is a passed checklist, not proof that the data or the model is compliant.")


if __name__ == "__main__":
    main()
