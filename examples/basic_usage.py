"""
Basic example demonstrating the core functionality of SecureML.

This example shows how to:
1. Anonymize a dataset
2. Train a model with differential privacy
3. Check a dataset against GDPR
4. Generate synthetic data

These are separate tools. Each one starts from the original data and gives a different
kind of result: a table to share, a model to share, a report, and invented records.

Run:  python examples/basic_usage.py
Everything it needs is installed with SecureML.
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import torch
import torch.nn as nn

from secureml import (
    anonymize,
    check_compliance,
    differentially_private_train,
    generate_synthetic_data,
)
from secureml.compliance import get_nlp_model

K = 25
IDENTIFIERS = ["user_id", "name", "email"]
FEATURES = ["age", "income", "credit_score", "purchase_amount"]


def create_sample_data(rows=2000):
    """Create a sample dataset with some sensitive information."""
    np.random.seed(42)

    income = np.random.normal(50000, 15000, rows).clip(10000).round(2)
    purchase_amount = np.random.exponential(100, rows).round(2)
    # Customers with a high income and large purchases are more often premium customers
    score = (income - 50000) / 7500 + (purchase_amount - 100) / 50
    is_premium = np.random.random(rows) < 1 / (1 + np.exp(-score))

    return pd.DataFrame({
        "user_id": range(rows),
        "name": [f"User {i}" for i in range(rows)],
        "email": [f"user{i}@example.com" for i in range(rows)],
        "age": np.random.randint(18, 80, rows),
        "income": income,
        "credit_score": np.random.randint(300, 850, rows),
        "purchase_amount": purchase_amount,
        "is_premium": is_premium.astype(int),
    })


def define_model():
    """Define a simple neural network model for binary classification."""
    return nn.Sequential(
        nn.Linear(len(FEATURES), 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
        nn.Sigmoid(),
    )


def scale_features(data):
    """
    Bring the features to a similar range, using fixed limits.

    Limits computed from the data would reveal something about it that the privacy budget
    does not cover.
    """
    return pd.DataFrame({
        "age": (data["age"] - 50) / 30,
        "income": data["income"].clip(0, 100000) / 50000 - 1,
        "credit_score": (data["credit_score"] - 575) / 275,
        "purchase_amount": data["purchase_amount"].clip(0, 500) / 100 - 1,
    })


def prepare_language_model():
    """
    Load the model that searches text for names, without downloading anything.

    If en_core_web_sm is missing, an empty model takes its place. Names of people and places
    inside text are then not found, but e-mail addresses and phone numbers still are.
    """
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "blank_model"
        spacy.blank("en").to_disk(path)
        get_nlp_model(str(path))


def main():
    # Reminders from Opacus and PyTorch. For a real release, note that the default random
    # generator is not cryptographically secure.
    warnings.filterwarnings("ignore", message="Secure RNG turned off")
    warnings.filterwarnings("ignore", message="Full backward hook is firing")
    warnings.filterwarnings("ignore", message="Optimal order is the largest alpha")

    data = create_sample_data()
    print("Original data sample:")
    print(data.head().to_string())
    print(f"Number of records: {len(data)}")

    # Step 1: Anonymize the dataset
    print("\n--- Anonymizing data ---")
    # k-anonymity does not change sensitive columns, so columns that identify a person on
    # their own have to be removed. The other columns are quasi-identifiers here: they are
    # made coarser until every combination is shared by at least k people.
    anonymized_data = anonymize(
        data.drop(columns=IDENTIFIERS),
        method="k-anonymity",
        k=K,
        sensitive_columns=["income", "credit_score", "purchase_amount"],
    ).reset_index(drop=True)
    print("Data sample after k-anonymity:")
    print(anonymized_data.head().to_string())
    print(f"Different ages: {data['age'].nunique()} before, {anonymized_data['age'].nunique()} after (lower ends of ranges)")
    group_sizes = anonymized_data.astype({"age": str, "is_premium": str}).groupby(["age", "is_premium"]).size()
    print(f"Smallest group with the same age and is_premium: {group_sizes.min()} people (k={K})")
    print("The exact incomes are still there. Round them if somebody could recognise them.")
    assert group_sizes.min() >= K
    assert anonymized_data["age"].nunique() < data["age"].nunique()
    assert not set(IDENTIFIERS) & set(anonymized_data.columns)

    # Step 2: Train a model with differential privacy
    print("\n--- Training model with differential privacy ---")
    # This uses the original values: the noise added during training limits what the finished
    # model reveals about any one record. The last 500 records are only used for testing.
    training_data = scale_features(data).assign(is_premium=data["is_premium"])
    train, test = training_data[:-500], training_data[-500:]
    torch.manual_seed(42)
    dp_model = differentially_private_train(
        define_model(),
        train,
        epsilon=1.0,
        delta=1e-5,
        framework="pytorch",
        target_column="is_premium",
        criterion=nn.BCELoss(),  # the model ends with a sigmoid and has one output
        validation_split=0,
        batch_size=64,
        epochs=5,
        learning_rate=0.01,
    )
    dp_model.eval()
    with torch.no_grad():
        predicted = dp_model(torch.tensor(test[FEATURES].to_numpy(np.float32))).numpy().ravel() > 0.5
    accuracy = (predicted == test["is_premium"]).mean()
    baseline = test["is_premium"].value_counts(normalize=True).max()
    print(f"Accuracy on 500 other records: {accuracy:.2f} (always the larger class: {baseline:.2f})")
    assert accuracy > baseline + 0.05

    # Step 3: Check compliance with GDPR
    print("\n--- Checking GDPR compliance ---")
    prepare_language_model()
    # The check cannot verify these statements. Only write down what is really the case.
    model_config = {"supports_forget_request": True, "architecture": "neural_network"}
    metadata = {"consent_obtained": True, "data_storage_location": "EU"}

    raw_report = check_compliance(
        {"data": data, **metadata}, model_config=model_config, regulation="GDPR"
    )
    print("Original data:")
    print(raw_report)
    assert any("email" in issue["issue"] for issue in raw_report.issues)

    report = check_compliance(
        {"data": anonymized_data, **metadata}, model_config=model_config, regulation="GDPR"
    )
    print("\nData after k-anonymity:")
    print(report)
    assert len(report.issues) < len(raw_report.issues)
    print("\nThe report only covers a few automatic checks. It is no proof of legal compliance.")

    # Step 4: Generate synthetic data
    print("\n--- Generating synthetic data ---")
    # Names and addresses are replaced with invented ones. The other columns get values with a
    # similar distribution as the original.
    synthetic_data = generate_synthetic_data(
        data.drop(columns="user_id"),
        num_samples=500,
        method="statistical",
        sensitive_columns=["name", "email"],
        seed=42,
    )
    print("Synthetic data sample:")
    print(synthetic_data.head().to_string())
    print(f"Number of synthetic records: {len(synthetic_data)}")
    print(f"Mean income: {data['income'].mean():.0f} original, {synthetic_data['income'].mean():.0f} synthetic")
    assert len(synthetic_data) == 500
    assert not synthetic_data["email"].isin(data["email"]).any()
    assert abs(synthetic_data["income"].mean() / data["income"].mean() - 1) < 0.05


if __name__ == "__main__":
    main()
