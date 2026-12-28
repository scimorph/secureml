"""
Answer CCPA access, deletion and opt-out requests, and document in an audit trail that it was done.

A shop's marketing team keeps customers and orders. Consumers ask for a copy of their data, for
its deletion, or not to have it sold or shared. Every request goes through an AuditTrail, which
must not turn into a new copy of the personal data. Before data goes to an advertising partner,
check_compliance looks at the export.

Run:  python examples/use_cases/marketing_ccpa_requests.py
Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import hashlib
import hmac
import json
import logging
import secrets
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml import AuditTrail, check_compliance, get_audit_logs
from secureml.compliance import get_nlp_model

TODAY = date(2025, 6, 30)
MIN_GROUP = 10


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so check_compliance uses it too
    print("Note: en_core_web_sm is not installed, so names in free text are not detected.\n")


class Shop:
    """The customer and order tables, and the operations that CCPA requests need."""

    def __init__(self, n=300, seed=4):
        rng = np.random.default_rng(seed)
        self.customers = pd.DataFrame({
            "customer_name": [f"Customer {i}" for i in range(n)],
            "email_address": [f"customer{i}@example.com" for i in range(n)],
            "region": rng.choice(["CA-N", "CA-S", "CA-E"], n, p=[0.6, 0.38, 0.02]),
            "opted_out": False,
        })
        buyers = rng.integers(0, n, 4 * n)
        self.orders = pd.DataFrame({
            "email_address": [f"customer{i}@example.com" for i in buyers],
            "amount": rng.gamma(2, 20, 4 * n).round(2),
            "delivered": True,
        })
        # Customer 8 still waits for a parcel
        self.orders.loc[len(self.orders)] = ["customer8@example.com", 49.9, False]
        # In production, keep this key in a key store, away from the logs (see examples/keys)
        self._log_key = secrets.token_bytes(32)

    def reference(self, email):
        """A pseudonym for the logs. A plain hash could be reversed by hashing known addresses."""
        return hmac.new(self._log_key, email.lower().encode(), hashlib.sha256).hexdigest()[:16]

    def access(self, email):
        customer = self.customers[self.customers["email_address"] == email]
        orders = self.orders[self.orders["email_address"] == email]
        return {"customer": customer.to_dict("records"), "orders": orders.to_dict("records")}

    def delete(self, email):
        """Delete everything except open orders, which the CCPA allows to complete first."""
        mine = self.orders["email_address"] == email
        kept = mine & ~self.orders["delivered"]
        self.orders = self.orders[~mine | kept]
        if not kept.any():
            self.customers = self.customers[self.customers["email_address"] != email]
        return {"orders_deleted": mine.sum() - kept.sum(), "open_orders_kept": kept.sum()}

    def opt_out(self, email):
        self.customers.loc[self.customers["email_address"] == email, "opted_out"] = True


def handle(shop, request, log_dir):
    """Carry out one request and log it. Returns the data for the consumer, if they asked for it."""
    audit = AuditTrail("ccpa_request", log_dir=log_dir, regulations=["CCPA"])
    email, answer = request["email"], None
    details = {"received": request["received"].isoformat(), "answered": TODAY.isoformat()}
    if request["type"] != "opt_out" and not request["verified"]:
        # Sending data to an impostor would be a breach. An opt-out needs no proof of identity.
        status, details["reason"] = "rejected", "identity could not be verified"
    else:
        status = "completed"
        if request["type"] == "access":
            answer = shop.access(email)
            details["orders_sent"] = len(answer["orders"])  # the number, not the content
        elif request["type"] == "delete":
            details.update(shop.delete(email))
            if details["open_orders_kept"]:
                status = "partially_completed"
        else:
            shop.opt_out(email)
    audit.log_user_request(request["type"], shop.reference(email), details, status)
    audit.close()
    return answer


def check_export(name, export, metadata, log_dir):
    """Check data for the advertising partner, log the result and return whether it may leave."""
    report = check_compliance({"data": export, **metadata}, regulation="CCPA", max_samples=len(export))
    audit = AuditTrail("partner_export", log_dir=log_dir, regulations=["CCPA"])
    allowed = not report.has_issues()
    audit.log_compliance_check(name, "CCPA", allowed, {"issues": [i["issue"] for i in report.issues]})
    audit.close()
    print(f"Export '{name}' ({len(export)} rows): {'no findings' if allowed else 'BLOCKED'}")
    for issue in report.issues:
        print(f"  [{issue['severity']}] {issue['issue']}")
    return allowed


def main():
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the files only

    shop = Shop()
    requests = [
        {"type": "access", "email": "customer3@example.com", "verified": True, "received": date(2025, 6, 12)},
        {"type": "delete", "email": "customer5@example.com", "verified": True, "received": date(2025, 6, 2)},
        {"type": "delete", "email": "customer8@example.com", "verified": True, "received": date(2025, 6, 20)},
        {"type": "access", "email": "customer9@example.com", "verified": False, "received": date(2025, 6, 21)},
        {"type": "opt_out", "email": "customer7@example.com", "verified": False, "received": date(2025, 6, 25)},
    ]

    with tempfile.TemporaryDirectory() as folder:
        prepare_language_model(folder)
        log_dir = str(Path(folder) / "audit")

        answers = [handle(shop, request, log_dir) for request in requests]
        copy = answers[0]
        print(f"Access request: a copy with {len(copy['orders'])} orders, starting with")
        print("  " + json.dumps(copy["customer"][0], default=str))
        assert len(copy["customer"]) == 1 and copy["orders"]
        assert answers[3] is None, "data was sent without a verified identity"

        left = shop.access("customer5@example.com")
        assert not left["customer"] and not left["orders"]
        waiting = shop.access("customer8@example.com")
        assert [order["delivered"] for order in waiting["orders"]] == [False]
        print("Deletion requests: customer 5 is gone; customer 8 is kept until one parcel arrives\n")

        # Read the evidence back from the log files
        events = get_audit_logs(operation_name="ccpa_request", log_dir=log_dir)
        logged = pd.DataFrame([event for event in events if event["event_type"] == "user_request"])
        details = pd.json_normalize(logged["details"].tolist())
        taken = pd.to_datetime(details["answered"]) - pd.to_datetime(details["received"])
        table = logged[["request_type", "user_id", "status"]].assign(days=taken.dt.days)
        print("Requests in the audit trail (the CCPA allows 45 days, 15 business days for opt-outs):")
        print(table.sort_values("days", ascending=False).to_string(index=False) + "\n")
        assert len(table) == len(requests) and (taken <= timedelta(days=45)).all()
        assert sorted(table["status"]) == ["completed"] * 3 + ["partially_completed", "rejected"]
        # Given an address, the holder of the key can still find that person's requests
        assert shop.reference("customer5@example.com") in set(table["user_id"])

        # The partner may only get data of people who did not opt out
        allowed_people = shop.customers[~shop.customers["opted_out"]]
        assert "customer7@example.com" not in set(allowed_people["email_address"])
        metadata = {"contains_ca_residents": True, "data_shared_with_third_parties": True}
        people = allowed_people.drop(columns="opted_out")
        assert not check_export("customer list", people, metadata, log_dir)

        # The partner only needs to know where to advertise. Leave out regions with few customers.
        per_region = people.groupby("region").size().rename("customers").reset_index()
        per_region = per_region[per_region["customers"] >= MIN_GROUP]
        assert "CA-E" not in set(per_region["region"])
        metadata["ccpa_disclosure_provided"] = True  # only after putting the notice on the website
        assert check_export("customers per region", per_region, metadata, log_dir)
        print("  " + per_region.to_string(index=False).replace("\n", "\n  "))

        # The logs outlive the deleted data, so they must not contain it
        text = "".join(path.read_text() for path in Path(log_dir).glob("*.log"))
        assert "@example.com" not in text and "Customer " not in text
        print("\nNo names or addresses in the audit logs, only keyed references.")

    print("Those references are pseudonyms, not anonymous: whoever has the key can link them to people.")
    print("Not covered here: backups, service providers that hold copies, and models trained on the data.")


if __name__ == "__main__":
    main()
