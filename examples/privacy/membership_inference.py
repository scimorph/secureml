"""
Can someone with access to a model tell who was in its training data?

A clinic trains a model on patients of a study. Being in the study is sensitive in itself. The
attacker has the records of some people and asks the model about each of them: if its loss is
unusually low, the person was probably in the training data. The script runs this attack on

- a network that has memorised its training data,
- the same network trained by differentially_private_train.

Run:       python examples/privacy/membership_inference.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import copy
import math
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from secureml import differentially_private_train

EPSILON = 2.0
DELTA = 1e-4  # below 1 / number of patients
PATIENTS = 1000
MEASUREMENTS = 30


def make_patients(rows, rng):
    """Invented patients. Some measurements matter, and a fifth of the outcomes is chance."""
    x = rng.normal(size=(rows, MEASUREMENTS))
    outcome = x[:, :3].sum(axis=1) > 0
    outcome ^= rng.random(rows) < 0.2
    data = pd.DataFrame(x, columns=[f"measurement_{i}" for i in range(MEASUREMENTS)])
    data["relapse"] = outcome.astype(int)
    return data


def to_tensors(data):
    x = torch.tensor(data.drop(columns="relapse").to_numpy(np.float32))
    return x, torch.tensor(data["relapse"].to_numpy(np.int64))


def train_without_privacy(model, data, epochs=60):
    """Train for so long that the network learns the individual patients by heart."""
    x, y = to_tensors(data)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimizer.step()
    return model


def losses(model, data):
    """The loss of every single record: low if the model is sure of the true outcome."""
    x, y = to_tensors(data)
    model.eval()
    with torch.no_grad():
        return nn.functional.cross_entropy(model(x), y, reduction="none").numpy()


def accuracy(model, data):
    x, y = to_tensors(data)
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def attack(model, members, others):
    """Guess membership from the loss, and return how well that works."""
    member_losses, other_losses = losses(model, members), losses(model, others)
    is_member = np.r_[np.ones(len(members)), np.zeros(len(others))]
    # AUC: the chance that a random member has a lower loss than a random other person
    auc = roc_auc_score(is_member, -np.r_[member_losses, other_losses])
    # A concrete rule: "member" if the loss is below the average training loss, a number that
    # is often published together with a model. It is not covered by epsilon: a small help
    # for the attacker that a careful release would avoid
    threshold = member_losses.mean()
    return {
        "accuracy, members": accuracy(model, members),
        "accuracy, others": accuracy(model, others),
        "attack AUC": auc,
        "members recognised": (member_losses < threshold).mean(),
        "others wrongly accused": (other_losses < threshold).mean(),
    }


def main():
    # Opacus reminds us that its default random generator is not cryptographically secure
    # and PyTorch warns about how Opacus hooks into it. Neither changes this comparison.
    warnings.filterwarnings("ignore", message="Secure RNG turned off")
    warnings.filterwarnings("ignore", message="Full backward hook is firing")

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    members = make_patients(PATIENTS, rng)  # used for training
    others = make_patients(PATIENTS, rng)  # same kind of people, not used

    start = nn.Sequential(nn.Linear(MEASUREMENTS, 64), nn.ReLU(), nn.Linear(64, 2))
    overfit = train_without_privacy(copy.deepcopy(start), members)
    private = differentially_private_train(
        model=copy.deepcopy(start),
        data=members,
        target_column="relapse",
        epsilon=EPSILON,
        delta=DELTA,
        epochs=20,
        batch_size=100,
        learning_rate=0.005,
        validation_split=0,  # train on every member, so that all of them can be attacked
        verbose=False,
    )

    results = pd.DataFrame({
        "without privacy": attack(overfit, members, others),
        f"epsilon {EPSILON}": attack(private, members, others),
    })
    print(f"{PATIENTS} members, {PATIENTS} others. An attack AUC of 0.5 is as good as guessing.\n")
    print(results.round(3).to_string())

    # Differential privacy limits every attack on the model, also ones not invented yet
    limit = (math.exp(EPSILON) - 1 + 2 * DELTA) / (math.exp(EPSILON) + 1)
    advantage = results.loc["members recognised"] - results.loc["others wrongly accused"]
    print(f"\nRecognised minus wrongly accused: {advantage.iloc[0]:.3f} without privacy, "
          f"{advantage.iloc[1]:.3f} with")
    print(f"Guaranteed limit for attacks that only use the model, at epsilon {EPSILON}: {limit:.3f}")
    print("\nThis simple attack gains almost nothing on the private model, but that alone proves little:")
    print("stronger attacks exist. What counts is the limit, and at this epsilon it still allows")
    print("a lot. A smaller epsilon lowers it. Regularisation or fewer epochs also weaken this")
    print("attack, but without any guarantee.")

    assert results.loc["attack AUC"].iloc[0] > 0.65, "the overfit model should leak"
    assert results.loc["attack AUC"].iloc[1] < 0.56, "the private model should hardly leak"
    assert advantage.iloc[1] <= limit
    assert results.loc["accuracy, others"].iloc[1] > 0.65, "the private model should be useful"


if __name__ == "__main__":
    main()
