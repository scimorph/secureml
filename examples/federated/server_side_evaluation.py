"""Watch a federated training round by round, and keep the best model.

Four hospitals train a model that predicts a long stay. The coordinating server has a small
reference dataset that it may use, for example from volunteers. The example shows

- evaluate_fn: the server tests the shared model after every round, and keeps the best weights
- strategy_kwargs: options for Flower's FedAvg strategy, used here for two things:
  - on_fit_config_fn: instructions to the hospitals per round (more local epochs at the start)
  - evaluate_metrics_aggregation_fn: average the accuracy that hospitals measure on their own data

Run:  python examples/federated/server_side_evaluation.py   (all hospitals run on this computer)

Records are not exchanged, but weights and scores are, and those can reveal something about the
records too. Add differential privacy (see private_training.py) if that matters.
"""

import logging

import numpy as np
import pandas as pd
import torch

from secureml import federated
from secureml.federated import FederatedConfig, train_federated

HOSPITALS = ["north", "south", "east", "west"]
FEATURES = ["age", "prior_visits", "blood_pressure", "lives_alone"]
TARGET = "long_stay"
ROUNDS = 10


def make_patients(rows, rng):
    """Invent patients. The features are scaled to about -1..1."""
    patients = pd.DataFrame(rng.uniform(-1, 1, (rows, len(FEATURES))), columns=FEATURES)
    risk = 3 * patients["age"] + 4 * patients["blood_pressure"] * patients["lives_alone"]
    risk += patients["prior_visits"] + rng.logistic(scale=0.8, size=rows)
    patients[TARGET] = (risk > 0).astype(int)
    return patients


def make_model():
    return torch.nn.Sequential(torch.nn.Linear(len(FEATURES), 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))


def score(model, patients):
    """Loss and accuracy of the model."""
    model.eval()
    targets = torch.tensor(patients[TARGET].to_numpy())
    with torch.no_grad():
        outputs = model(torch.tensor(patients[FEATURES].to_numpy(np.float32)))
        loss = torch.nn.functional.cross_entropy(outputs, targets)
    return loss.item(), (outputs.argmax(dim=1) == targets).float().mean().item()


def load_weights(model, weights):
    """Flower passes weights as a list of arrays, in the order of the state_dict."""
    model.load_state_dict({key: torch.tensor(array) for key, array in zip(model.state_dict(), weights)})


class ServerSide:
    """What the server does besides averaging the weights."""

    def __init__(self, reference):
        self.reference = reference
        self.model = make_model()  # A copy for testing, separate from the model that is trained
        self.history = {}
        self.best_loss, self.best_weights = float("inf"), None

    def evaluate(self, server_round, weights, config):
        """evaluate_fn: called before the first round (as round 0) and after every round."""
        load_weights(self.model, weights)
        loss, accuracy = score(self.model, self.reference)
        self.history[server_round] = {"loss": loss, "reference accuracy": accuracy}
        if loss < self.best_loss:
            self.best_loss, self.best_weights = loss, [array.copy() for array in weights]
        return loss, {"accuracy": accuracy}

    def fit_config(self, server_round):
        """on_fit_config_fn: "epochs" is the setting that the SecureML clients follow."""
        return {"epochs": 10 if server_round <= 3 else 5}

    def average_accuracy(self, results):
        """evaluate_metrics_aggregation_fn: results holds (number of patients, metrics) per hospital."""
        total = sum(count for count, _ in results)
        accuracy = sum(count * metrics["accuracy"] for count, metrics in results) / total
        # Flower calls this after the evaluation on the server, so the round is the latest one
        self.history[max(self.history)].update({"hospital accuracy": accuracy, "hospitals": len(results)})
        return {"accuracy": accuracy}


def main():
    logging.getLogger("flwr").setLevel(logging.ERROR)  # hide the round-by-round log of Flower
    # Simulate the hospitals one after the other in this process. Starting Ray for a training this
    # small would take longer than the training. There is no public option for this yet.
    federated._HAS_RAY = False

    rng = np.random.default_rng(2)
    torch.manual_seed(2)
    hospitals = {name: make_patients(100, rng) for name in HOSPITALS}
    server_side = ServerSide(reference=make_patients(600, rng))
    # The reference data selects the best round, so the final score needs data that nobody has used
    test_patients = make_patients(3000, rng)

    model = train_federated(
        model=make_model(),
        client_data_fn=lambda: hospitals,
        config=FederatedConfig(num_rounds=ROUNDS, min_fit_clients=4, min_available_clients=4),
        target_column=TARGET,
        learning_rate=0.02,
        test_split=0.2,  # Each hospital tests on 20% of its patients. Without it, it reports accuracy 0.0
        evaluate_fn=server_side.evaluate,
        strategy_kwargs={
            "on_fit_config_fn": server_side.fit_config,
            "evaluate_metrics_aggregation_fn": server_side.average_accuracy,
        },
    )

    history = pd.DataFrame(server_side.history).T
    history.insert(0, "local epochs", [0] + [server_side.fit_config(r)["epochs"] for r in range(1, ROUNDS + 1)])
    history.index.name = "round"
    print(history.drop(columns="hospitals").round(3).to_string(na_rep="-"))

    assert list(history.index) == list(range(ROUNDS + 1))
    assert (history["hospitals"].dropna() == len(HOSPITALS)).all() and history["hospitals"].count() == ROUNDS
    assert history["reference accuracy"].iloc[-1] > history["reference accuracy"].iloc[0] + 0.1

    # train_federated returns the model of the last round, which is not always the best one
    last_loss, _ = score(model, server_side.reference)
    assert abs(last_loss - history["loss"].iloc[-1]) < 1e-5
    best_round = int(history["loss"].idxmin())
    best_model = make_model()
    load_weights(best_model, server_side.best_weights)
    print(f"\nBest round on the reference data: {best_round} of {ROUNDS}")
    test_loss = {}
    for label, candidate in (("last round", model), (f"round {best_round}", best_model)):
        loss, accuracy = score(candidate, test_patients)
        test_loss[label] = loss
        print(f"  {label}: test loss {loss:.3f}, test accuracy {accuracy:.3f}")
        assert accuracy > 0.8
    assert best_round < ROUNDS and test_loss[f"round {best_round}"] < test_loss["last round"]
    print("The loss rises while the accuracy stays the same: the model learned the few training patients by")
    print("heart and became too sure of its predictions. Fewer rounds or epochs would have been enough.")

    print("\nThe reference data has to resemble the patients of the hospitals. Compare the two accuracy columns:")
    gap = (history["reference accuracy"] - history["hospital accuracy"]).abs().iloc[-1]
    print(f"in the last round they differ by {gap:.3f}. With 80 test patients in all hospitals that can be")
    print("chance. If a gap persists with more patients, the reference data misleads you.")


if __name__ == "__main__":
    main()
