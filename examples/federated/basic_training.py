"""Four small hospitals train one model together without pooling their patient records.

Each hospital has too few patients for a good model of its own. train_federated() sends
the model to every hospital, trains it there, and averages the resulting weights in each
round, so the final model learns from all patients while the records stay in place.

Run:  python examples/federated/basic_training.py   (all hospitals run on this computer)

What this does NOT give you: model weights can still leak information about the
training records. Combine federated learning with differential privacy
(FederatedConfig(apply_differential_privacy=True, ...)) if that matters.
"""

import copy
import logging
import os
import tempfile

# Do not print the log of every simulated hospital. Ray reads this when it is imported.
os.environ.setdefault("RAY_LOG_TO_DRIVER", "0")

import numpy as np
import pandas as pd
import torch

from secureml.federated import FederatedConfig, train_federated

HOSPITALS = ["north", "south", "east", "west"]
PATIENTS_PER_HOSPITAL = 50
FEATURES = [
    "age", "bmi", "blood_pressure", "heart_rate", "glucose", "sodium",
    "creatinine", "hemoglobin", "prior_visits", "days_in_hospital",
]
TARGET = "readmitted"
ROUNDS = 6
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.02


def make_patients(rows, risk_weights, rng):
    """Invented patients, with every measurement already scaled to mean 0 and variance 1."""
    values = rng.normal(size=(rows, len(FEATURES)))
    risk = values @ risk_weights + rng.logistic(scale=0.5, size=rows)
    patients = pd.DataFrame(values, columns=FEATURES)
    patients[TARGET] = (risk > 0).astype(int)
    return patients


def to_tensors(patients):
    x = torch.tensor(patients[FEATURES].values, dtype=torch.float32)
    y = torch.tensor(patients[TARGET].values, dtype=torch.long)
    return x, y


def train_alone(model, patients):
    """Ordinary training at one hospital, with as many epochs as federated training."""
    x, y = to_tensors(patients)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(ROUNDS * LOCAL_EPOCHS):
        for batch in torch.randperm(len(x)).split(16):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimizer.step()
    return model


def accuracy(model, patients):
    x, y = to_tensors(patients)
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def main():
    logging.getLogger("flwr").setLevel(logging.ERROR)  # hide the round-by-round log
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    risk_weights = rng.normal(size=len(FEATURES))
    hospitals = {
        name: make_patients(PATIENTS_PER_HOSPITAL, risk_weights, rng) for name in HOSPITALS
    }
    new_patients = make_patients(5000, risk_weights, rng)

    # All models start from the same weights, so only the training differs.
    # train_federated() and train_alone() update the model they get, hence the copies.
    untrained = torch.nn.Linear(len(FEATURES), 2)
    alone = {
        name: accuracy(train_alone(copy.deepcopy(untrained), patients), new_patients)
        for name, patients in hospitals.items()
    }

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "federated_model.pt")
        model = train_federated(
            model=copy.deepcopy(untrained),
            client_data_fn=lambda: hospitals,  # one dataset per hospital
            config=FederatedConfig(
                num_rounds=ROUNDS,
                min_fit_clients=len(HOSPITALS),
                min_available_clients=len(HOSPITALS),
            ),
            model_save_path=path,
            target_column=TARGET,
            epochs=LOCAL_EPOCHS,
            batch_size=16,
            learning_rate=LEARNING_RATE,
        )
        # The saved file holds the weights only, so the architecture is needed to load it
        restored = torch.nn.Linear(len(FEATURES), 2)
        restored.load_state_dict(torch.load(path, weights_only=True))

    before = accuracy(untrained, new_patients)
    federated = accuracy(model, new_patients)

    print("\nAccuracy on 5000 new patients")
    print(f"  untrained model        {before:.3f}")
    for name, score in alone.items():
        print(f"  trained only at {name:<6} {score:.3f}")
    print(f"  federated, 4 hospitals {federated:.3f}")

    assert accuracy(restored, new_patients) == federated, "the saved model must be the same"
    assert federated > max(alone.values()), "should beat every single-site model"
    assert federated > np.mean(list(alone.values())) + 0.02
    print("\nThe federated model beats every single-site model, and no records were pooled.")


if __name__ == "__main__":
    main()
