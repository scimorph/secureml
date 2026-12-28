"""Federated learning when every client sees a different mix of classes ("non-IID" data).

Three factories train a model that recognises the condition of a pump from its sensors. Most
pumps in one factory are fine, most in the second have a leak, most in the third a worn bearing.
The example compares, per factory, a model trained there alone with the federated model, and
shows why plain accuracy is misleading when one class dominates.

Run:       python examples/federated/non_iid_clients.py

The rows stay with their client, but the exchanged weights can still reveal something about
them, for example which class a client has most of.
"""

import copy
import logging
import os
import sys

# Do not print the log of every simulated client. Ray reads this when it is imported.
os.environ.setdefault("RAY_LOG_TO_DRIVER", "0")

import numpy as np
import pandas as pd

try:
    import flwr  # noqa: F401
    import torch
except ImportError as error:
    print(f"This example needs PyTorch and Flower ({error}).")
    print("They are installed together with secureml: pip install secureml")
    sys.exit(0)

from secureml.federated import FederatedConfig, train_federated

CLASSES = ["ok", "leak", "worn bearing"]
FEATURES = ["pressure", "vibration", "temperature"]
CLASS_CENTRES = np.array([[0.8, -0.8, -0.5], [-1.0, 0.0, 0.0], [0.6, 1.0, 0.7]])
# Share of each class per factory
CLASS_MIX = {
    "north": [0.94, 0.03, 0.03],
    "south": [0.03, 0.94, 0.03],
    "west": [0.03, 0.03, 0.94],
}
ROUNDS = 5
LOCAL_EPOCHS = 3
LEARNING_RATE = 0.01


def make_pumps(mix, rows, rng):
    """Invented, already scaled sensor values of pumps whose classes follow the given mix."""
    label = rng.choice(len(CLASSES), rows, p=mix)
    table = pd.DataFrame(rng.normal(CLASS_CENTRES[label], 0.6), columns=FEATURES)
    table["condition"] = label  # target
    return table


def make_model():
    return torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))


def train_together(start, clients):
    """Train a copy of the start model with the given clients. All of them run on this computer."""
    torch.manual_seed(0)
    return train_federated(
        model=copy.deepcopy(start),
        client_data_fn=lambda: clients,
        config=FederatedConfig(
            num_rounds=ROUNDS, min_fit_clients=len(clients), min_available_clients=len(clients)
        ),
        target_column="condition",
        epochs=LOCAL_EPOCHS,
        learning_rate=LEARNING_RATE,
    )


def train_alone(start, data):
    """Ordinary training in one factory, with as many epochs as the federated model gets."""
    torch.manual_seed(0)
    model = copy.deepcopy(start)
    x = torch.tensor(data[FEATURES].values, dtype=torch.float32)
    y = torch.tensor(data["condition"].values)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(ROUNDS * LOCAL_EPOCHS):
        for batch in torch.randperm(len(x)).split(32):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimizer.step()
    return model


def evaluate(model, data):
    """Accuracy, and the average share of each class that is recognised (balanced accuracy)."""
    with torch.no_grad():
        predicted = model(torch.tensor(data[FEATURES].values, dtype=torch.float32)).argmax(1).numpy()
    correct = pd.Series(predicted == data["condition"].values)
    return correct.mean(), correct.groupby(data["condition"].values).mean().mean()


def main():
    logging.getLogger("flwr").setLevel(logging.ERROR)  # hide the round-by-round log
    rng = np.random.default_rng(3)
    torch.manual_seed(3)
    factories = {name: make_pumps(mix, 400, rng) for name, mix in CLASS_MIX.items()}
    tests = {name: make_pumps(mix, 2000, rng) for name, mix in CLASS_MIX.items()}

    print("Pumps per condition in the training data of each factory:")
    counts = {name: np.bincount(data["condition"], minlength=3) for name, data in factories.items()}
    print(pd.DataFrame(counts, index=CLASSES).T.to_string())

    start = make_model()
    federated = train_together(start, factories)

    rows = {}
    for name, test in tests.items():
        alone = evaluate(train_alone(start, factories[name]), test)
        together = evaluate(federated, test)
        rows[name] = {
            "always majority": test["condition"].value_counts(normalize=True).max(),
            "alone": alone[0],
            "federated": together[0],
            "alone (balanced)": alone[1],
            "federated (balanced)": together[1],
        }
    scores = pd.DataFrame(rows).T
    print("\nAccuracy on new pumps of each factory. 'Balanced' counts every condition equally:")
    print(scores.round(3).to_string())

    # Skewed clients pull the shared model in different directions between two averages. Fewer
    # local epochs and more rounds reduce that, at the price of more communication.
    home_loss = (scores["alone"] - scores["federated"]).max()
    gain = (scores["federated (balanced)"] - scores["alone (balanced)"]).min()
    print(f"\nThe federated model is up to {home_loss:.3f} less accurate on a factory's usual mix, because it")
    print("does not favour the condition that is most common there. In return it recognises the rare")
    print(f"conditions: balanced accuracy is at least {gain:.3f} higher in every factory.")

    assert (scores["alone (balanced)"] < 0.85).all(), "a lone factory should miss rare conditions"
    assert (scores["federated (balanced)"] > 0.85).all(), "the shared model should know them all"
    assert gain > 0.05


if __name__ == "__main__":
    main()
