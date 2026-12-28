"""Federated learning with differential privacy.

Three clinics train a model that predicts missed appointments. Averaging weights alone does not
protect the patients, so every clinic clips the influence of each record and adds noise while it
trains. The example shows

- that FederatedConfig(epsilon=...) is the budget of a clinic for ALL rounds together,
- that more rounds therefore need more noise per step,
- how the accuracy develops from round to round.

Run:       python examples/federated/private_training.py

What epsilon means here: it protects single records against anyone who sees the updates of a
clinic. A patient with several records, or records in several clinics, is protected less. Loading
the data, choosing settings by looking at it, and the test data are not covered. The noise comes
from PyTorch's ordinary random generator, which is not a cryptographic one.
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
    from opacus.accountants import PRVAccountant
    from opacus.accountants.utils import get_noise_multiplier
except ImportError as error:
    print(f"This example needs PyTorch, Opacus and Flower ({error}).")
    print("They are installed together with secureml: pip install secureml")
    sys.exit(0)

from secureml.federated import FederatedConfig, train_federated

EPSILON = 1.0
DELTA = 1e-5  # should be well below 1 / number of records
ROUNDS = 6
RECORDS = 1000
BATCH_SIZE = 50
STEPS_PER_EPOCH = RECORDS // BATCH_SIZE
EFFECTS = np.array([1.5, -1.0, 0.8, 0.0])


def make_appointments(rows, rng):
    """Invented, already scaled data: waiting time, reminders sent, distance, age."""
    x = rng.normal(size=(rows, 4))
    chance = 1 / (1 + np.exp(-2 * x @ EFFECTS))
    table = pd.DataFrame(x, columns=["waiting_time", "reminders", "distance", "age"])
    table["missed"] = (rng.random(rows) < chance).astype(int)  # target
    return table


def noise_for(rounds):
    """The noise multiplier that keeps this many rounds of one local epoch within EPSILON."""
    return get_noise_multiplier(target_epsilon=EPSILON, target_delta=DELTA,
                                sample_rate=1 / STEPS_PER_EPOCH, epochs=rounds, accountant="prv")


def epsilon_of(noise, rounds):
    """The epsilon that a clinic really spends with this noise."""
    accountant = PRVAccountant()
    accountant.history = [(noise, 1 / STEPS_PER_EPOCH, rounds * STEPS_PER_EPOCH)]
    return accountant.get_epsilon(delta=DELTA)


def accuracy(model, data):
    x = torch.tensor(data.drop(columns="missed").values, dtype=torch.float32)
    with torch.no_grad():
        predicted = model(x).argmax(dim=1).numpy()
    return float((predicted == data["missed"].values).mean())


def train_private(start, clinics, test):
    """Train with differential privacy and return the accuracy before and after every round."""
    history = []

    def evaluate(server_round, weights, config):
        """Called by the server with the averaged weights; round 0 is the untrained model."""
        model = copy.deepcopy(start)
        with torch.no_grad():
            for tensor, weight in zip(model.state_dict().values(), weights):
                tensor.copy_(torch.as_tensor(weight))
        history.append(accuracy(model, test))
        return 0.0, {"accuracy": history[-1]}

    model = train_federated(
        model=copy.deepcopy(start),
        client_data_fn=lambda: clinics,
        config=FederatedConfig(
            num_rounds=ROUNDS, min_fit_clients=3, min_available_clients=3,
            apply_differential_privacy=True, epsilon=EPSILON, delta=DELTA,
        ),
        target_column="missed",
        epochs=1,
        batch_size=BATCH_SIZE,
        learning_rate=0.01,
        max_grad_norm=1.0,
        evaluate_fn=evaluate,
    )
    assert accuracy(model, test) == history[-1], "the returned model should be the last one"
    return history


def main():
    logging.getLogger("flwr").setLevel(logging.ERROR)  # hide the round-by-round log
    rng = np.random.default_rng(5)
    torch.manual_seed(5)
    clinics = {name: make_appointments(RECORDS, rng) for name in ("north", "south", "west")}
    test = make_appointments(4000, rng)
    start = torch.nn.Linear(4, 2)

    history = train_private(start, clinics, test)

    # train_federated does not report the noise it chose. This repeats its calculation.
    noise = {rounds: noise_for(rounds) for rounds in (1, ROUNDS, 5 * ROUNDS)}
    print(f"\nNoise per step that keeps a whole training within epsilon {EPSILON}, delta {DELTA}:")
    for rounds, value in noise.items():
        used = "  <- used here" if rounds == ROUNDS else ""
        print(f"  {rounds:2} rounds: noise multiplier {value:.2f}, "
              f"epsilon spent {epsilon_of(value, rounds):.2f}{used}")
    reused = epsilon_of(noise[1], ROUNDS)
    print(f"With the noise for a single round, {ROUNDS} rounds would spend epsilon {reused:.2f} instead. That")
    print("is why the number of rounds must be fixed before the training starts.")

    majority = test["missed"].value_counts(normalize=True).max()
    best = ((test.drop(columns="missed").values @ EFFECTS > 0) == test["missed"]).mean()
    print("\nAccuracy on the test data after each round (0 = untrained):")
    print("  " + "  ".join(f"{server_round}: {value:.3f}" for server_round, value in enumerate(history)))
    print(f"  always the most common answer: {majority:.3f}, the rule behind the data: {best:.3f}")
    print("Once the accuracy levels off, more rounds only mean more noise. In real use, decide")
    print("this on public or synthetic data: choosing it on patient data costs privacy too.")

    assert len(history) == ROUNDS + 1
    assert epsilon_of(noise[ROUNDS], ROUNDS) <= EPSILON * 1.02
    assert history[-1] > majority + 0.15, "private training should still learn"
    assert noise[1] < noise[ROUNDS] < noise[5 * ROUNDS] and reused > EPSILON * 1.5


if __name__ == "__main__":
    main()
