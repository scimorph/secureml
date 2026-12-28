"""
Measure how accuracy depends on epsilon, averaged over several random seeds.

A telecom company is deciding on a privacy budget for a model that predicts which
subscribers cancel. One training run per epsilon says little, because the noise is random:
the difference between two seeds can be larger than the difference between two budgets.
The script therefore repeats every setting and prints the mean and the spread.

The comparison uses invented data. Comparing budgets on real data uses up privacy budget
too, as the last lines of the output explain.

Run:       python examples/privacy/epsilon_tradeoff.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import statistics
import warnings

import numpy as np
import torch
from torch import nn

from secureml import differentially_private_train

EPSILONS = [0.1, 0.3, 1.0, 8.0]
SEEDS = range(5)
DELTA = 1e-5  # well below 1 / number of subscribers
TRAIN_ROWS = 600
FEATURES = 8
TRAINING = {"epochs": 8, "batch_size": 100, "learning_rate": 0.02}


def make_subscribers(rows: int, seed: int) -> np.ndarray:
    """Invent subscribers: scaled features, then the label (1 = cancels) as the last column."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (rows, FEATURES))
    weights = np.array([3, -3, 2, -2, 1, -1, 0, 0])  # the last two features are irrelevant
    cancels = rng.random(rows) < 1 / (1 + np.exp(-2 * x @ weights))
    return np.column_stack([x, cancels])


def new_model(seed: int) -> nn.Module:
    """Create a model. The seed also controls the batches and the noise that follow."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(FEATURES, 16), nn.ReLU(), nn.Linear(16, 2))


def train_private(data: np.ndarray, epsilon: float, seed: int) -> nn.Module:
    return differentially_private_train(
        model=new_model(seed),
        data=data,
        epsilon=epsilon,
        delta=DELTA,
        validation_split=0,  # there is a separate test set
        verbose=False,
        **TRAINING,
    )


def train_without_privacy(data: np.ndarray, seed: int) -> nn.Module:
    model = new_model(seed)
    x = torch.tensor(data[:, :-1], dtype=torch.float32)
    y = torch.tensor(data[:, -1]).long()
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING["learning_rate"])
    for _ in range(TRAINING["epochs"]):
        for batch in torch.randperm(len(x)).split(TRAINING["batch_size"]):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimizer.step()
    return model


def accuracy(model: nn.Module, data: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        predicted = model(torch.tensor(data[:, :-1], dtype=torch.float32)).argmax(dim=1)
    return float((predicted.numpy() == data[:, -1]).mean())


def main() -> None:
    # Reminders from Opacus and PyTorch that do not matter for this comparison. For a real
    # release, note that the default random generator is not cryptographically secure.
    warnings.filterwarnings("ignore", message="Secure RNG turned off")
    warnings.filterwarnings("ignore", message="Full backward hook is firing")
    warnings.filterwarnings("ignore", message="Optimal order is the largest alpha")

    torch.set_num_threads(1)  # faster than several threads for such a small model

    train = make_subscribers(TRAIN_ROWS, seed=1)
    test = make_subscribers(5000, seed=2)
    majority = max(test[:, -1].mean(), 1 - test[:, -1].mean())

    results = {}
    for epsilon in EPSILONS:
        results[f"{epsilon:g}"] = [accuracy(train_private(train, epsilon, s), test) for s in SEEDS]
    results["no privacy"] = [accuracy(train_without_privacy(train, s), test) for s in SEEDS]

    print(f"Accuracy on 5000 new subscribers, {len(SEEDS)} runs per row, delta={DELTA}")
    print(f"(always predicting the larger class: {majority:.3f})\n")
    print(f"{'epsilon':<12}{'mean':>7}{'std':>8}{'worst':>8}{'best':>8}")
    for label, values in results.items():
        print(
            f"{label:<12}{statistics.mean(values):>7.3f}{statistics.stdev(values):>8.3f}"
            f"{min(values):>8.3f}{max(values):>8.3f}"
        )

    print("\nHow to use such a table")
    print("  - A smaller epsilon is a stronger limit on what the model reveals about one row.")
    print("    Take the smallest one whose accuracy, also in the worst run, is good enough.")
    print(f"  - It holds for {TRAIN_ROWS} rows. More rows usually give a better accuracy for the")
    print("    same epsilon, so repeat the comparison for your own data size.")
    print("  - On real data every run uses budget, also the runs that you throw away: a simple")
    print(f"    upper limit is the sum, here {len(SEEDS)} x {sum(EPSILONS):g} = {len(SEEDS) * sum(EPSILONS):g}. Compare budgets on synthetic")
    print("    or public data, then train once on the real data.")

    means = {label: statistics.mean(values) for label, values in results.items()}
    # Compare settings that are far apart; neighbours can swap places by chance
    assert means["8"] > means["0.1"] + 0.05, "a larger budget should help"
    assert means["8"] > majority + 0.1, "the model should learn something with epsilon=8"
    assert means["no privacy"] >= means["8"] - 0.02, "noise should not improve the model"


if __name__ == "__main__":
    main()
