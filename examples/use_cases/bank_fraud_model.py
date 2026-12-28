"""
Train a fraud model with differential privacy on imbalanced data, and keep an audit trail.

A bank has one row per account and month, and only about 3% of the accounts are fraudulent.
On such data accuracy is useless: a model that never reports fraud is right 97% of the time.
The usual remedy, a larger loss weight for fraud, has a catch with differential privacy: every
row's gradient is clipped to `max_grad_norm`, which cuts the extra weight off again unless the
limit is raised as well. The script trains with `differentially_private_train` in three ways,
measures how much fraud is caught, records every step in an audit trail, and has the model
description checked against GDPR.

Run:       python examples/use_cases/bank_fraud_model.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import logging
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import torch
from torch import nn

from secureml import AuditTrail, ComplianceAuditor, differentially_private_train, get_audit_logs
from secureml.compliance import get_nlp_model

EPSILON, DELTA = 3.0, 1e-5
SETTINGS = {"epochs": 12, "batch_size": 256, "learning_rate": 0.02}
FEATURES = ["night_share", "new_payees", "foreign_share", "amount_ratio"]
# (weight of fraud in the loss, limit for the gradient of one row). The weight is a round number
# based on a publicly known fraud rate: computing it from the rows would leak outside the budget.
RUNS = {
    "ordinary loss": (1.0, 1.0),
    "weight, clip 1": (10.0, 1.0),
    "weight, clip 10": (10.0, 10.0),
}


def make_accounts(rows, seed):
    """Invent accounts. Fraud shows up as night-time, foreign and unusually large payments."""
    rng = np.random.default_rng(seed)
    fraud = rng.random(rows) < 0.03
    return pd.DataFrame({
        "night_share": np.clip(rng.beta(2, 8, rows) + 0.15 * fraud, 0, 1),
        "new_payees": rng.poisson(1 + 1.5 * fraud),
        "foreign_share": np.clip(rng.beta(1, 9, rows) + 0.12 * fraud, 0, 1),
        "amount_ratio": rng.lognormal(0.5 * fraud, 0.5, rows),
        "fraud": fraud.astype(int),
    })


def scale(accounts):
    """Use fixed limits: a mean or maximum taken from the rows would leak outside the budget."""
    scaled = accounts.copy()
    scaled["night_share"] = accounts["night_share"] * 2 - 0.5
    scaled["new_payees"] = accounts["new_payees"].clip(0, 8) / 4 - 0.5
    scaled["foreign_share"] = accounts["foreign_share"] * 2 - 0.5
    scaled["amount_ratio"] = accounts["amount_ratio"].clip(0, 5) / 2 - 0.5
    return scaled


def train(accounts, fraud_weight, max_grad_norm):
    torch.manual_seed(4)
    model = nn.Sequential(nn.Linear(len(FEATURES), 8), nn.Tanh(), nn.Linear(8, 1))
    return differentially_private_train(
        model=model,
        data=accounts,
        target_column="fraud",
        epsilon=EPSILON,
        delta=DELTA,
        max_grad_norm=max_grad_norm,
        criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(fraud_weight)),
        validation_split=0,
        verbose=False,  # the loss per epoch is computed on the raw rows and is not private
        **SETTINGS,
    )


def evaluate(model, accounts):
    """Count what happens if every account with a fraud score above 0.5 is reviewed."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(accounts[FEATURES].to_numpy(np.float32))).numpy().ravel()
    reported, fraud = logits > 0, accounts["fraud"].to_numpy() == 1
    return {
        "accuracy": float((reported == fraud).mean()),
        "fraud_caught": float(reported[fraud].mean()),
        "accounts_reviewed": int(reported.sum()),
        "false_alarms": int((reported & ~fraud).sum()),
    }


def prepare_language_model(folder):
    """The checker loads en_core_web_sm and would try to download it. Avoid that if it is missing."""
    if not spacy.util.is_package("en_core_web_sm"):
        path = Path(folder) / "blank_model"
        spacy.blank("en").to_disk(path)
        get_nlp_model(str(path))  # cached; enough here, because the check reads no text


def main():
    # Opacus and PyTorch warn about the random generator and about hooks; neither matters here,
    # but real training should use Opacus' secure random mode.
    warnings.filterwarnings("ignore", message="Secure RNG turned off")
    warnings.filterwarnings("ignore", message="Full backward hook is firing")
    warnings.filterwarnings("ignore", message="Optimal order is the largest alpha")
    logging.getLogger("secureml.audit").propagate = False  # audit events go to the files only

    train_set, test_set = scale(make_accounts(8000, seed=1)), scale(make_accounts(4000, seed=2))
    frauds = int(test_set["fraud"].sum())
    print(f"{len(train_set)} accounts to train on, {len(test_set)} to test, {frauds} of those are fraud")

    with tempfile.TemporaryDirectory() as folder:
        log_dir = str(Path(folder) / "audit")
        audit = AuditTrail("fraud_model", log_dir=log_dir, regulations=["GDPR"])
        results = {}
        try:
            audit.log_data_access("accounts", list(train_set.columns), len(train_set), "fraud detection")
            for name, (weight, clip) in RUNS.items():
                model = train(train_set, weight, clip)
                results[name] = evaluate(model, test_set)
                audit.log_model_training(
                    model_type="neural network",
                    dataset_name="accounts",
                    parameters={**SETTINGS, "fraud_weight": weight},
                    metrics=results[name],
                    privacy_parameters={"epsilon": EPSILON, "delta": DELTA, "max_grad_norm": clip},
                )
        except Exception as error:
            audit.log_error(type(error).__name__, str(error))
            audit.close("error")
            raise
        audit.close()

        print(f"\n{'':16}accuracy  fraud caught  reviewed  false alarms")
        print(f"{'never report':16}{1 - frauds / len(test_set):8.3f}  {0:12.0%}  {0:8}  {0:12}")
        for name, r in results.items():
            print(f"{name:16}{r['accuracy']:8.3f}  {r['fraud_caught']:12.0%}  "
                  f"{r['accounts_reviewed']:8}  {r['false_alarms']:12}")

        print("The model with the lowest accuracy catches the most fraud. Its extra weight only works")
        print("because the clipping limit was raised with it, at the price of more noise.")

        # Differential privacy does not answer erasure requests, so describe the model honestly
        prepare_language_model(folder)
        report = ComplianceAuditor("GDPR", log_dir=log_dir).audit_model(
            {"model_type": "neural network", "supports_forget_request": False}, "fraud_model"
        )
        print("\nGDPR check of the model description:")
        for issue in report.issues:
            print(f"  [{issue['severity']}] {issue['issue']}\n      {issue['recommendation']}")

        trainings = [e for e in get_audit_logs(operation_name="fraud_model", log_dir=log_dir)
                     if e["event_type"] == "model_training"]
        checks = [e for e in get_audit_logs(log_dir=log_dir) if e["event_type"] == "compliance_check"]
        print(f"\nAudit trail: {len(trainings)} training runs, {len(checks)} compliance check, "
              f"passed: {checks[0]['result']}")

    # Each run spends its own budget. Privacy losses add up, also for models that are thrown away.
    spent = sum(e["privacy_parameters"]["epsilon"] for e in trainings)
    print(f"All runs used the same accounts: together at most epsilon {spent:g}, delta {len(trainings) * DELTA:g}.")
    print("The guarantee is per row. An account with a row for several months is protected less.")

    caught = {name: r["fraud_caught"] for name, r in results.items()}
    assert caught["weight, clip 10"] > 0.5
    assert caught["weight, clip 10"] > caught["ordinary loss"] + 0.2
    assert caught["weight, clip 10"] > caught["weight, clip 1"] + 0.2
    assert len(trainings) == len(RUNS) and [i["component"] for i in report.issues] == ["Model"]
    assert checks[0]["result"] is False


if __name__ == "__main__":
    main()
