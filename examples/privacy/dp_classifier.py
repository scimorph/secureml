"""
Train a tabular classifier with differential privacy and compare it with a normal one.

A bank wants to predict which customers will miss a payment. The model is shared outside the
team, so it must not reveal whether a particular customer was in the training data.
`differentially_private_train` clips the influence of each customer on each training step
and adds noise. The script trains the same network with and without that protection.

Run:       python examples/privacy/dp_classifier.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import copy
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from secureml import differentially_private_train

EPSILON = 2.0
DELTA = 1e-5  # Keep this well below 1 / number of customers
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.01
FEATURES = ["age", "income", "card_use", "late_payments", "has_mortgage"]


def make_customers(rows: int, seed: int) -> pd.DataFrame:
    """Invent customers whose risk depends on their card use, late payments and income."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "age": rng.integers(18, 81, rows),
            "income": rng.lognormal(10.6, 0.4, rows).round(-2),
            "card_use": rng.beta(2, 3, rows).round(3),
            "late_payments": rng.poisson(0.8, rows),
            "has_mortgage": rng.random(rows) < 0.35,
        }
    )
    risk = 5 * (data["card_use"] - 0.4) + 1.2 * (data["late_payments"] - 0.8)
    risk -= 1.5 * (data["income"] / 40_000 - 1)
    data["missed_payment"] = (rng.random(rows) < 1 / (1 + np.exp(-risk))).astype(int)
    return data


def scale(data: pd.DataFrame) -> pd.DataFrame:
    """
    Bring the features to a similar range with fixed, publicly known limits.

    A mean or maximum computed from the training data would itself reveal something about
    the customers, and the privacy budget would not cover it.
    """
    scaled = data.copy()
    scaled["age"] = (data["age"] - 50) / 30
    scaled["income"] = data["income"].clip(0, 150_000) / 50_000 - 1
    scaled["card_use"] = data["card_use"] * 2 - 1
    scaled["late_payments"] = data["late_payments"].clip(0, 5) / 2 - 1
    return scaled


def train_without_privacy(model: nn.Module, data: pd.DataFrame) -> nn.Module:
    """An ordinary training loop with the same optimizer, epochs and batch size."""
    x, y = to_tensors(data)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss_function(model(x[batch]), y[batch]).backward()
            optimizer.step()
    return model


def to_tensors(data: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.tensor(data[FEATURES].to_numpy(np.float32))
    return x, torch.tensor(data["missed_payment"].to_numpy(np.int64))


def accuracy(model: nn.Module, data: pd.DataFrame) -> float:
    x, y = to_tensors(data)
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def main() -> None:
    # Opacus reminds us that its default random generator is not cryptographically secure
    # and PyTorch warns about how Opacus hooks into it. Neither changes this comparison.
    warnings.filterwarnings("ignore", message="Secure RNG turned off")
    warnings.filterwarnings("ignore", message="Full backward hook is firing")

    train = scale(make_customers(4000, seed=1))
    test = scale(make_customers(2000, seed=2))

    # One output per class, without a softmax: the default loss (cross entropy) applies it
    torch.manual_seed(0)
    initial_model = nn.Sequential(nn.Linear(len(FEATURES), 16), nn.ReLU(), nn.Linear(16, 2))

    print(f"Training on {len(train)} customers with epsilon={EPSILON}, delta={DELTA}")
    private_model = differentially_private_train(
        model=copy.deepcopy(initial_model),
        data=train,
        target_column="missed_payment",
        epsilon=EPSILON,
        delta=DELTA,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        validation_split=0,  # We have a separate test set, so train on every row
    )
    normal_model = train_without_privacy(copy.deepcopy(initial_model), train)

    share = test["missed_payment"].mean()
    majority = max(share, 1 - share)
    private_accuracy = accuracy(private_model, test)
    normal_accuracy = accuracy(normal_model, test)

    print("\nAccuracy on 2000 new customers")
    print(f"  always predict the larger class   {majority:.3f}")
    print(f"  with differential privacy         {private_accuracy:.3f}")
    print(f"  without privacy                   {normal_accuracy:.3f}")

    print("\nWhat this protects, and what it does not")
    print(f"  - Epsilon {EPSILON} limits what the model weights reveal about any one training row.")
    print("    It is a limit on the risk, not anonymity: a smaller epsilon is a stronger limit.")
    print("  - If a customer has several rows, the protection of that customer is weaker.")
    print("  - The table itself, and the loss and accuracy printed for each epoch above, are")
    print("    not protected. Do not publish them with the model (verbose=False hides them).")

    # Both models must have learned something, and privacy should cost only a little here
    assert normal_accuracy > majority + 0.05
    assert private_accuracy > majority + 0.05
    assert private_accuracy > normal_accuracy - 0.05


if __name__ == "__main__":
    main()
