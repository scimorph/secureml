"""Federated training when some, or all, of the clients have bad data.

Five clinics train a model together. A clinic whose data cannot be read fails, and the
training goes on without it. If nobody completes a round, train_federated() raises a
RuntimeError. The dangerous case is a clinic that does not fail: a single missing value makes
its weights NaN, and averaging spreads that to everyone. So check the data before training.

Run:  python examples/federated/client_failures.py   (all clinics run on this computer)
"""

import logging

import numpy as np
import pandas as pd
import torch

from secureml import federated
from secureml.federated import FederatedConfig, train_federated

CLINICS = ["north", "south", "east", "west", "harbor"]
FEATURES = ["age", "bmi", "glucose", "heart_rate"]
TARGET = "readmitted"
RISK = np.array([1.2, -0.8, 1.0, 0.5])


class FailureLog(logging.Handler):
    """Collect the errors of clients instead of printing a traceback for each round."""

    def __init__(self):
        super().__init__()
        self.failures = {}

    def emit(self, record):
        if record.exc_info and record.args:
            clinic = CLINICS[int(record.args[0])]  # Flower numbers clients in dictionary order
            self.failures.setdefault(clinic, []).append(record.exc_info[1])


def make_patients(rows, rng):
    """Invented patients, with every measurement already scaled to mean 0 and variance 1."""
    values = rng.normal(size=(rows, len(FEATURES)))
    patients = pd.DataFrame(values, columns=FEATURES)
    patients[TARGET] = (values @ RISK + rng.logistic(scale=0.4, size=rows) > 0).astype(int)
    return patients


def problems(patients):
    """What each clinic should check on its own computer before it joins."""
    numbers = patients.select_dtypes("number")
    found = [f"{col} is not numeric" for col in patients if col not in numbers]
    found += [f"{col} has missing or infinite values" for col in numbers
              if not np.isfinite(numbers[col]).all()]
    if TARGET not in patients or not patients[TARGET].isin([0, 1]).all():
        found.append(f"{TARGET} must be 0 or 1")
    return found


def train(clinics, log):
    """Train a new model. Return it with the clinics that failed and their errors."""
    log.failures = {}
    torch.manual_seed(1)
    model = torch.nn.Linear(len(FEATURES), 2)
    config = FederatedConfig(num_rounds=3, min_fit_clients=len(clinics), min_available_clients=len(clinics))
    train_federated(
        model, lambda: clinics, config, target_column=TARGET, epochs=4, batch_size=16, learning_rate=0.03
    )
    return model, log.failures


def accuracy(model, patients):
    with torch.no_grad():
        predicted = model(torch.tensor(patients[FEATURES].to_numpy(np.float32))).argmax(dim=1)
    return float((predicted.numpy() == patients[TARGET]).mean())


def show_failures(failures):
    for clinic, errors in failures.items():
        print(f"   {clinic} failed in {len(errors)} calls: {type(errors[0]).__name__}: {str(errors[0])[:70]}")


def main():
    logging.getLogger("flwr").setLevel(logging.CRITICAL)
    log = FailureLog()
    logging.getLogger("secureml.federated").addHandler(log)
    logging.getLogger("secureml.federated").propagate = False
    # Run the clinics one after the other in this process. That is much faster for a small
    # example than starting Ray, and the errors of the clients can be collected. There is no
    # public option for it yet, so this sets an internal flag.
    federated._HAS_RAY = False

    rng = np.random.default_rng(3)
    healthy = {name: make_patients(60, rng) for name in CLINICS}
    new_patients = make_patients(4000, rng)

    print("1. All clinics are fine")
    model, failures = train(healthy, log)
    best = accuracy(model, new_patients)
    print(f"   failed clinics: {len(failures)}, accuracy {best:.3f}")
    assert not failures

    print("\n2. Two clinics cannot train: text in a column, and an unknown label")
    text, label = healthy["south"].copy(), healthy["east"].copy()
    text["glucose"] = "see file"
    label.loc[0, TARGET] = 9
    model, failures = train({**healthy, "south": text, "east": label}, log)
    show_failures(failures)
    remaining = accuracy(model, new_patients)
    print(f"   accuracy with the other three: {remaining:.3f}")
    assert set(failures) == {"south", "east"}
    assert remaining > 0.75

    print("\n3. Nobody can train")
    broken = {name: text for name in CLINICS}
    try:
        train(broken, log)
    except RuntimeError as error:
        print(f"   RuntimeError: {error}")
    else:
        raise AssertionError("training without any working client must not look successful")
    assert set(log.failures) == set(CLINICS)

    print("\n4. One missing value fails silently and ruins the model of all clinics")
    gap = healthy["west"].copy()
    gap.loc[5, "bmi"] = np.nan
    clinics = {**healthy, "west": gap}
    model, failures = train(clinics, log)
    finite = all(torch.isfinite(weights).all() for weights in model.parameters())
    print(f"   failed clinics: {len(failures)}, all weights are numbers: {finite}")

    print("\n5. Check the data first, and train with the clinics that pass")
    accepted = {}
    for name, patients in clinics.items():
        found = problems(patients)
        if found:
            print(f"   {name} is left out: {'; '.join(found)}")
        else:
            accepted[name] = patients
    model, failures = train(accepted, log)
    checked = accuracy(model, new_patients)
    print(f"   accuracy: {checked:.3f}")
    assert set(clinics) - set(accepted) == {"west"} and not failures
    assert all(torch.isfinite(weights).all() for weights in model.parameters())
    assert checked > 0.75
    print("\nTell the clinic only which check failed: error messages and samples can contain patient data.")


if __name__ == "__main__":
    main()
