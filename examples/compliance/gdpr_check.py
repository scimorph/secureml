"""
Check a gym's membership table against GDPR, fix what is found, and check again.

Shows check_compliance on a dataset, its metadata and a model description, how to read the
issues and warnings of the report, and why a clean report is not proof of compliance.

Run:  python examples/compliance/gdpr_check.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml import check_compliance
from secureml.compliance import get_nlp_model


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so check_compliance uses it too
    print("Note: en_core_web_sm is not installed. E-mail addresses and phone numbers in text")
    print("are still found by pattern, but names of people and places in text are not.\n")


def make_members(n=200):
    rng = np.random.default_rng(7)
    birth = pd.Timestamp("1960-01-01") + pd.to_timedelta(rng.integers(0, 16000, n), unit="D")
    notes = np.full(n, "prefers mornings", dtype=object)
    notes[3] = "write to member3@example.com"
    notes[8] = "call 555-555-0108 first"
    return pd.DataFrame({
        "full_name": [f"Member {i}" for i in range(n)],
        "email": [f"member{i}@example.com" for i in range(n)],
        "date_of_birth": birth,
        "health_data": rng.choice(["none", "asthma", "knee"], n),
        "notes": notes,
        "plan": rng.choice(["basic", "plus", "gold"], n, p=[0.6, 0.3, 0.1]),
        "visits_per_month": rng.poisson(6, n),
    })


def minimise(members):
    """Keep only what a model of visit frequency needs, in a coarser form."""
    age = (pd.Timestamp("2025-01-01") - members["date_of_birth"]).dt.days // 365
    decade = age // 10 * 10
    return pd.DataFrame({
        "age_band": decade.astype(str) + "-" + (decade + 9).astype(str),
        "plan": members["plan"],
        "visits_per_month": members["visits_per_month"],
    })


def show(title, report):
    print(f"--- {title} ---")
    print(f"{len(report.issues)} issues, {len(report.warnings)} warnings, "
          f"{len(report.passed_checks)} passed checks")
    for issue in report.issues:
        print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
    for warning in report.warnings:
        print(f"  [warning] {warning['component']}: {warning['warning']}")
    print()


def main():
    with tempfile.TemporaryDirectory() as folder:
        prepare_language_model(folder)

    members = make_members()

    # Before: raw table, stored outside the EU, no consent record, model cannot forget anyone.
    before = check_compliance(
        {"data": members, "data_storage_location": "US-East"},
        model_config={"model_type": "regression", "supports_forget_request": False},
        regulation="GDPR",
        max_samples=len(members),  # the default reads only 100 random rows of text
    )
    show("Before", before)

    column_issue = next(i["issue"] for i in before.issues if i["component"] == "Dataset")
    for column in ("full_name", "email", "date_of_birth", "health_data"):
        assert column in column_issue, f"{column} was not reported"
    content_issue = next(i["issue"] for i in before.issues if i["component"] == "Dataset Content")
    assert "possible email" in content_issue and "possible phone" in content_issue
    assert {w["component"] for w in before.warnings} == {"Metadata", "Data Storage"}
    assert any(i["component"] == "Model" for i in before.issues)

    # After: these values describe work that must really have been done. The checker reads
    # them, but it cannot verify them.
    reduced = minimise(members)
    after = check_compliance(
        {
            "data": reduced,
            "data_storage_location": "EU",
            "consent_obtained": True,
            "consent_date": "2024-11-02",
            "consent_scope": "planning of opening hours",
            "withdrawal_method": "member portal or front desk",
        },
        model_config={"model_type": "regression", "supports_forget_request": True},
        regulation="GDPR",
        max_samples=len(reduced),
    )
    show("After", after)
    assert not after.has_issues() and not after.has_warnings()

    # No findings only means that these heuristics found nothing. Small groups can still
    # single people out, so the table must not be called anonymous.
    groups = reduced.groupby(["age_band", "plan"]).size()
    print(f"Columns kept: {', '.join(reduced.columns)}")
    print(f"Smallest group sharing age band and plan: {groups.min()} member(s)")
    print("A clean report is a checklist result, not legal compliance or anonymity. See the")
    print("k-anonymity examples for limiting small groups.")


if __name__ == "__main__":
    main()
