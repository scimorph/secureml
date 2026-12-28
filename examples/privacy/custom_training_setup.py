"""
Bring your own optimizer, loss and network to differentially private training.

A telecom company wants to find customers who are about to leave. About 1 in 7 does, and the
team already has a network with batch normalization and preferred training settings. The
script passes all of that to `differentially_private_train`:

- `optimizer`, `optimizer_kwargs`: any PyTorch optimizer class and its extra arguments
- `criterion`: here a binary loss, for a network with a single output
- `target_column`: the label, wherever it is in a DataFrame. A NumPy array has no column names:
  there the last column is always the label.

It also shows what happens to batch normalization, which private training does not allow.

Run:       python examples/privacy/custom_training_setup.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from secureml import differentially_private_train

EPSILON, DELTA = 4.0, 1e-5
FEATURES = ["contract_months", "monthly_price", "support_calls", "data_use", "price_change"]


def make_customers(rows: int, seed: int) -> pd.DataFrame:
    """Invented customers, with features scaled to about -1..1. The label comes first."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.uniform(-1, 1, (rows, len(FEATURES))), columns=FEATURES)
    # Unhappy: many support calls and a higher price, unless the contract is still new
    score = 3 * data["support_calls"] + 3 * data["price_change"] * (data["contract_months"] + 1)
    data.insert(0, "leaves", (score + rng.logistic(size=rows) > 3.3).astype(int))
    return data


def make_network() -> nn.Module:
    """One output, a logit: the loss below applies the sigmoid itself."""
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(len(FEATURES), 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 1)
    )


def train(network: nn.Module, data: pd.DataFrame | np.ndarray, **options) -> nn.Module:
    torch.manual_seed(0)
    settings = {
        "epsilon": EPSILON,
        "delta": DELTA,
        "epochs": 12,
        "batch_size": 128,
        "learning_rate": 0.5,
        "optimizer": torch.optim.SGD,
        "optimizer_kwargs": {"momentum": 0.9, "weight_decay": 1e-4},
        "criterion": nn.BCEWithLogitsLoss(),
        "validation_split": 0,  # There is a separate test set
        "verbose": False,
    }
    return differentially_private_train(model=network, data=data, **{**settings, **options})


def ranking_quality(model: nn.Module, data: pd.DataFrame) -> float:
    """
    Area under the ROC curve: how often a leaving customer gets a higher score than a loyal one.

    0.5 is guessing. Accuracy would be misleading, as 'nobody leaves' is right 85% of the time.
    """
    model.eval()
    with torch.no_grad():
        scores = model(torch.tensor(data[FEATURES].to_numpy(np.float32)))
    return float(roc_auc_score(data["leaves"], scores.numpy().ravel()))


def main() -> None:
    # Opacus reminds us that its default random generator is not cryptographically secure
    # and PyTorch warns about how Opacus hooks into it. Neither matters for this demo.
    warnings.filterwarnings("ignore", message="Secure RNG turned off")
    warnings.filterwarnings("ignore", message="Full backward hook is firing")
    warnings.filterwarnings("ignore", message="Optimal order is the largest alpha")

    customers = make_customers(4000, seed=1)
    new_customers = make_customers(4000, seed=2)
    print(f"{len(customers)} customers, {customers['leaves'].mean():.0%} leave")

    print("\n1. DataFrame, label chosen with target_column")
    network = make_network()
    model = train(network, customers, target_column="leaves")
    quality = ranking_quality(model, new_customers)
    untrained = ranking_quality(network, new_customers)
    print(f"  ranking quality {quality:.3f} (0.5 = guessing), epsilon={EPSILON}, delta={DELTA}")
    assert quality > 0.8

    print("\n2. What happened to batch normalization")
    # BatchNorm computes with several customers at once, so the influence of one customer
    # cannot be limited. It is replaced in a copy: use the model that is returned.
    # Opacus wraps the network; the network itself is in _module.
    print(f"  passed in: {network[1]}")
    print(f"  returned:  {model._module[1]}")
    print(f"  ranking quality of the network passed in: {untrained:.3f}, it was not trained")
    assert isinstance(network[1], nn.BatchNorm1d)
    assert isinstance(model._module[1], nn.GroupNorm)
    assert untrained < quality - 0.1

    print("\n3. NumPy array: the last column is the label")
    array = customers[FEATURES + ["leaves"]].to_numpy()
    from_array = ranking_quality(train(make_network(), array), new_customers)
    print(f"  ranking quality {from_array:.3f}, the same training as in 1.")
    assert abs(from_array - quality) < 0.02

    print("\n4. Other optimizers")
    print(f"  {'SGD with momentum':<20}{quality:.3f}")
    choices = {
        "SGD, no momentum": (torch.optim.SGD, 0.5, {}),
        "RMSprop": (torch.optim.RMSprop, 0.01, {"alpha": 0.95}),
        "Adam (default)": (torch.optim.Adam, 0.01, {}),
    }
    for name, (optimizer, learning_rate, extra) in choices.items():
        other = train(
            make_network(),
            customers,
            target_column="leaves",
            optimizer=optimizer,
            learning_rate=learning_rate,
            optimizer_kwargs=extra,
        )
        score = ranking_quality(other, new_customers)
        print(f"  {name:<20}{score:.3f}")
        assert score > 0.75

    print(
        "\nThe optimizer does not change epsilon: the noise is added to the gradients before it sees"
        "\nthem. But every trained model costs budget. This script trained 5 on the same customers;"
        "\nreleasing or choosing among them can cost up to 5 x epsilon and 5 x delta."
        "\nCompare settings on public or synthetic data, then train once on the real data."
    )


if __name__ == "__main__":
    main()
