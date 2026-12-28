"""
See what the weight update options of FederatedConfig really do in a simulation.

At the start of a round every client receives the shared weights. These options change how
the client puts them into its own model before it trains:

    weight_update_strategy   "direct", "ema" (moving average) or "momentum"
    weight_mixing_rate       how much of the shared weights "ema" uses
    warmup_rounds            meant to start with a lower mixing rate
    apply_weight_constraints limit the relative change of each weight to max_weight_change

train_federated() creates its simulated clients anew for every round, from the ORIGINAL
model. Their "own model" is therefore always the untrained one, and nothing is remembered
between rounds. The script measures the consequences: how accurate the shared model is, and
how far it has moved away from the untrained weights after each round.

Clients started with start_federated_client() keep their model between rounds. The results
below do not apply to them.

Run:  python examples/federated/weight_update_strategies.py
"""

import copy
import logging

import numpy as np
import pandas as pd
import torch

from secureml import federated
from secureml.federated import FederatedConfig, train_federated

ROUNDS = 12
FEATURES = 6
FARMS = 3

SETTINGS = {
    "direct": {},
    "momentum": {"weight_update_strategy": "momentum", "weight_mixing_rate": 0.3},
    "direct, warmup": {"warmup_rounds": 3},
    "ema 0.5": {"weight_update_strategy": "ema", "weight_mixing_rate": 0.5},
    "ema 1.0, warmup": {
        "weight_update_strategy": "ema",
        "weight_mixing_rate": 1.0,
        "warmup_rounds": 3,
    },
    "ema 0.25": {"weight_update_strategy": "ema", "weight_mixing_rate": 0.25},
    "constraints": {"apply_weight_constraints": True, "max_weight_change": 0.2},
}


def make_fields(rows: int, effects: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Invent fields: scaled soil and weather values, then the label (1 = good harvest)."""
    x = rng.normal(size=(rows, FEATURES))
    good = x @ effects + rng.logistic(scale=0.3, size=rows) > 0
    return np.column_stack([x, good])


def to_vector(weights) -> np.ndarray:
    return np.concatenate([np.asarray(w).ravel() for w in weights])


def train(start: torch.nn.Module, farms: dict, options: dict):
    """Train a copy of the start model. Return it and its distance from the start per round."""
    start_vector = to_vector(start.state_dict().values())
    distances = []

    def record_distance(server_round, weights, _config):
        distances.append(float(np.linalg.norm(to_vector(weights) - start_vector)))
        return None  # no loss or metrics to report

    model = train_federated(
        model=copy.deepcopy(start),
        client_data_fn=lambda: farms,
        config=FederatedConfig(
            num_rounds=ROUNDS, min_fit_clients=FARMS, min_available_clients=FARMS, **options
        ),
        evaluate_fn=record_distance,  # called on the server, before round 1 and after every round
        epochs=5,
        batch_size=1000,  # all rows of a farm in one batch: no randomness between settings
        learning_rate=0.05,
    )
    return model, distances


def accuracy(model: torch.nn.Module, data: np.ndarray) -> float:
    with torch.no_grad():
        predicted = model(torch.tensor(data[:, :-1], dtype=torch.float32)).argmax(dim=1)
    return float((predicted.numpy() == data[:, -1]).mean())


def main() -> None:
    logging.getLogger("flwr").setLevel(logging.ERROR)  # hide the log of every round
    # Starting Ray for each of the seven small trainings would take minutes. Without Ray,
    # SecureML simulates the clients one after the other in this process, also creating them
    # anew each time. There is no public option for that, so this sets an internal flag.
    federated._HAS_RAY = False

    rng = np.random.default_rng(5)
    torch.manual_seed(5)
    effects = np.array([1.5, -1.2, 1.0, -0.8, 0.5, 0.0])
    farms = {f"farm-{i}": make_fields(150, effects, rng) for i in range(FARMS)}
    test = make_fields(5000, effects, rng)
    start = torch.nn.Linear(FEATURES, 2)

    rows, final = {}, {}
    for name, options in SETTINGS.items():
        model, distances = train(start, farms, options)
        final[name] = to_vector(model.state_dict().values())
        rows[name] = {
            "accuracy": accuracy(model, test),
            "round 1": distances[1],
            "round 6": distances[6],
            f"round {ROUNDS}": distances[ROUNDS],
        }
    table = pd.DataFrame(rows).T
    print(f"Accuracy on new fields after {ROUNDS} rounds (untrained model: {accuracy(start, test):.3f}),")
    print("and distance of the shared weights from the untrained weights:\n")
    print(table.round(3).to_string())

    def same(a: str, b: str) -> bool:
        return np.allclose(final[a], final[b], atol=1e-5)

    print("\nWhat follows for simulations")
    print(f"  momentum gives the same model as direct:           {same('momentum', 'direct')}")
    print("    (the first update of a new client has no previous step, so it copies the weights)")
    print(f"  warmup without ema gives the same model as direct: {same('direct, warmup', 'direct')}")
    print(f"  ema 1.0 with warmup_rounds=3 equals ema 0.25:      {same('ema 1.0, warmup', 'ema 0.25')}")
    print("    (every round is the first one for a new client, so the warmup never ends)")
    print("  ema and constraints pull the clients back towards the untrained model in every")
    print("  round. The distance stops growing, so more rounds do not help much.")
    print("  Constraints limit only the weights a client starts from, not what it sends back.")
    print("\nUse the default, weight_update_strategy='direct', for train_federated().")
    print("None of these options protects privacy; see private_training.py for that.")

    # If one of these fails, simulated clients behave differently now: update the text above
    assert same("momentum", "direct")
    assert same("direct, warmup", "direct")
    assert same("ema 1.0, warmup", "ema 0.25")
    assert not same("ema 0.5", "direct")

    last = f"round {ROUNDS}"
    growth = table[last] - table["round 6"]
    assert growth["direct"] > 0.5
    for name in ["ema 0.5", "ema 0.25", "constraints"]:
        assert abs(growth[name]) < 0.25 * growth["direct"], name
        assert table.loc[name, last] < table.loc["direct", last], name
    assert table.loc["direct", "accuracy"] > 0.85


if __name__ == "__main__":
    main()
