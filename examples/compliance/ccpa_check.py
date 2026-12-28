"""
Check a web shop's customer data and model against the CCPA (California).

Shows which metadata switches the CCPA checks on, how sharing data with third parties is
judged, and a model that can honor a consumer's deletion request before it is declared to.

Run:  python examples/compliance/ccpa_check.py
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
    print("Note: en_core_web_sm is not installed, so names in free text are not detected.\n")


def make_customers(n=80):
    rng = np.random.default_rng(3)
    visits = rng.poisson(8, n) + 1
    return pd.DataFrame({
        "customer_name": [f"Customer {i}" for i in range(n)],
        "email_address": [f"customer{i}@example.com" for i in range(n)],
        "contact": [f"555-555-{i:04d}" for i in range(n)],  # phone numbers under a vague name
        "visits": visits,
        "spend": (12.0 * visits + rng.normal(0, 10, n)).round(2),
    })


class SpendModel:
    """Predicts spend from visits. It keeps its training rows, so that it can forget one."""

    def __init__(self, customers):
        self.rows = customers.set_index("email_address")[["visits", "spend"]]
        self.fit()

    def fit(self):
        self.slope, self.intercept = np.polyfit(self.rows["visits"], self.rows["spend"], 1)

    def delete_consumer(self, email):
        self.rows = self.rows.drop(index=email)
        self.fit()  # deleting the row alone would leave its influence in the coefficients


def show(title, report):
    print(f"--- {title} ---")
    for issue in report.issues:
        print(f"  [{issue['severity']}] {issue['component']}: {issue['issue']}")
    for warning in report.warnings:
        print(f"  [warning] {warning['component']}: {warning['warning']}")
    for check in report.passed_checks:
        print(f"  [passed] {check}")
    print()


def components(report):
    return {issue["component"] for issue in report.issues}


def main():
    with tempfile.TemporaryDirectory() as folder:
        prepare_language_model(folder)
    customers = make_customers()

    # The checker only looks at the data if the metadata says that Californians are in it.
    # Leaving the entry out counts as "no", so a clean result here means nothing was checked.
    undeclared = check_compliance(customers, regulation="CCPA")
    show("Residency not declared: the data is not examined", undeclared)
    assert not undeclared.has_issues()

    metadata = {"contains_ca_residents": True, "data_shared_with_third_parties": True}
    model_info = {"model_type": "linear regression", "supports_deletion_request": False}
    first = check_compliance({"data": customers, **metadata}, model_info, regulation="CCPA")
    show("Californian customers, data shared, no disclosure", first)
    assert components(first) == {"Dataset", "Dataset Content", "Metadata"}
    assert "contact: contains possible phone" in str(first), "phone numbers were missed"
    assert [w["component"] for w in first.warnings] == ["Model"]

    # Declare deletion support only after showing that it works: the model must end up
    # exactly as if the consumer had never been in the training data.
    model = SpendModel(customers)
    old_slope = model.slope
    leaver = customers["email_address"].iloc[5]
    model.delete_consumer(leaver)
    customers = customers[customers["email_address"] != leaver]  # also delete the stored record
    never_seen = SpendModel(customers)
    assert leaver not in model.rows.index
    assert np.isclose(model.slope, never_seen.slope) and model.slope != old_slope
    print(f"Deleted {leaver}: slope {old_slope:.4f} -> {model.slope:.4f}, "
          f"same as a model that never saw them ({never_seen.slope:.4f})\n")

    # Share only what the partner needs, and give consumers the notice and opt-out link.
    shared = customers[["visits", "spend"]]
    assert len(shared) == 79, "the deleted consumer must not be shared either"
    metadata["ccpa_disclosure_provided"] = True
    model_info["supports_deletion_request"] = True
    second = check_compliance({"data": shared, **metadata}, model_info, regulation="CCPA")
    show("Direct identifiers removed, disclosure given, deletion works", second)
    assert not second.has_issues() and not second.has_warnings()

    print("The disclosure and deletion entries are your own statements: the checker trusts them.")
    print("Rows about single customers can still be personal information without a name, and the")
    print("CCPA has duties that are not checked here, such as answering requests within 45 days.")


if __name__ == "__main__":
    main()
