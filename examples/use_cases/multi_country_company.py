"""
One customer table, three laws: check it against GDPR, LGPD and CCPA and write one report.

A web shop has customers in the EU, in Brazil and in California. The same table, facts and
model are checked for each law. The differences between the results come partly from the laws
and partly from the way the checks work, which is why the report needs somebody to read it.

Run:  python examples/use_cases/multi_country_company.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml import ReportGenerator, check_compliance
from secureml.compliance import get_nlp_model

LAWS = {"GDPR": "European Union", "LGPD": "Brazil", "CCPA": "California"}

# The LGPD check looks for Portuguese column names. English ones pass without a word.
PORTUGUESE = {"full_name": "nome", "phone": "telefone", "home_address": "endereco"}

# What the company states about its processing. The checker believes it, so it has to be true.
FACTS = {
    "data_storage_location": "EU",
    "consent_obtained": True,
    "consent_date": "2025-02-01",
    "processing_basis": "Contract execution",
    "data_encrypted": True,
    "international_transfer": True,  # from Brazil to the servers in the EU
    "contains_ca_residents": True,
    "data_shared_with_third_parties": True,  # an advertising partner
}
# The laws have similar rights, but the checks use different names for them
MODEL = {"model_type": "purchase prediction", "supports_deletion_request": True,
         "supports_access_request": True}

# ReportGenerator fills compliance_report.html from its templates_dir. This one shows several
# reports on a page.
TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>{{ title }}</title><style>{{ css }}</style></head>
<body>
<h1>{{ title }}</h1>
<p>{{ rows }} customers, created {{ generation_time }}</p>
<table>
<tr><th>Law</th><th>Issues</th><th>Warnings</th><th>Passed checks</th></tr>
{% for law, result in reports.items() %}
<tr><td>{{ law }} ({{ places[law] }})</td><td>{{ result.issues|length }}</td>
<td>{{ result.warnings|length }}</td><td>{{ result.passed_checks|length }}</td></tr>
{% endfor %}
</table>
{% for law, result in reports.items() %}
<h2>{{ law }}</h2>
<ul>
{% for item in result.issues %}
<li class="{{ item.severity }}">{{ item.component }}: {{ item.issue }}<br>{{ item.recommendation }}</li>
{% endfor %}
{% for item in result.warnings %}
<li>{{ item.component }}: {{ item.warning }}<br>{{ item.recommendation }}</li>
{% endfor %}
</ul>
{% endfor %}
<p>These are automatic checks of names, text patterns and statements. They are not legal advice.</p>
</body>
</html>
"""
STYLE = """
body { font-family: sans-serif; max-width: 60em; margin: auto; }
td, th { border: 1px solid silver; padding: 4px 12px; text-align: left; }
.high { color: darkred; }
"""


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = folder / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so check_compliance uses it too
    print("Note: en_core_web_sm is not installed, so names and places in text are not detected.\n")


def make_customers(n=150):
    rng = np.random.default_rng(9)
    comments = np.full(n, "", dtype=object)
    comments[20] = "call me at 555-555-0162"
    return pd.DataFrame({
        "full_name": [f"Customer {i}" for i in range(n)],
        "email": [f"customer{i}@example.com" for i in range(n)],
        "phone": [f"555-555-{i:04d}" for i in range(n)],
        "home_address": [f"{i + 1} Example Street" for i in range(n)],
        "market": rng.choice(list(LAWS.values()), n),
        "comments": comments,
        "orders": rng.poisson(3, n),
    })


def found_columns(report):
    """The columns that a report names as personal data."""
    issues = [i["issue"] for i in report.issues if i["component"] == "Dataset"]
    return issues[0].split("columns: ")[1].split(", ") if issues else []


def check_all(customers):
    reports = {}
    for law in LAWS:
        table = customers.rename(columns=PORTUGUESE) if law == "LGPD" else customers
        reports[law] = check_compliance({"data": table, **FACTS}, MODEL, regulation=law,
                                        max_samples=len(table))
    return reports


def main():
    customers = make_customers()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        prepare_language_model(folder)
        reports = check_all(customers)
        untranslated = check_compliance({"data": customers, **FACTS}, MODEL, regulation="LGPD",
                                        max_samples=len(customers))

        templates = folder / "templates"
        templates.mkdir()
        (templates / "compliance_report.html").write_text(TEMPLATE, encoding="utf-8")
        generator = ReportGenerator(templates_dir=str(templates), custom_css=STYLE)
        path = generator.generate_compliance_report(
            reports["GDPR"],  # the template uses "reports" instead
            str(folder / "all_laws.html"),
            include_charts=False,
            additional_context={"title": "Customer table: GDPR, LGPD and CCPA", "reports": reports,
                                "places": LAWS, "rows": len(customers)},
        )
        page = Path(path).read_text(encoding="utf-8")

    summary = pd.DataFrame({law: report.summary() for law, report in reports.items()})
    print(summary.loc[["issues_count", "warnings_count", "passed_checks_count"]].to_string())
    for law, report in reports.items():
        print(f"\n{law} ({LAWS[law]})")
        for issue in report.issues:
            print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
        for warning in report.warnings:
            print(f"  [warning] {warning['component']}: {warning['warning']}")

    print(f"\nLGPD, personal columns found with English names:    {', '.join(found_columns(untranslated))}")
    print(f"LGPD, personal columns found with Portuguese names: {', '.join(found_columns(reports['LGPD']))}")
    print(f"\nCombined report written: {len(page) // 1024 + 1} KB, {page.count('<h2>')} laws")

    print("\nHow to read the differences:")
    print("- Data Transfer, the missing officer and the disclosure are checked for one law only.")
    print("- The GDPR model issue is about wording: that check wants 'supports_forget_request',")
    print("  the other two 'supports_deletion_request'. State both if deletion really works.")
    print("- CCPA names fewer columns, but reads the text of the others and finds e-mail and phone there.")

    assert set(found_columns(reports["GDPR"])) == {"full_name", "email", "phone", "home_address"}
    assert set(found_columns(reports["LGPD"])) == {"nome", "email", "telefone", "endereco"}
    assert found_columns(untranslated) == ["email"]
    for law, report in reports.items():
        assert any("possible phone" in issue["issue"] for issue in report.issues), law
        assert f"<h2>{law}</h2>" in page
        assert all(str(item["component"]) in page for item in report.issues + report.warnings)
    # Every law has a finding of its own
    assert "Model" in {i["component"] for i in reports["GDPR"].issues}
    assert "Data Transfer" in {i["component"] for i in reports["LGPD"].issues}
    assert "Metadata" in {i["component"] for i in reports["CCPA"].issues}


if __name__ == "__main__":
    main()
