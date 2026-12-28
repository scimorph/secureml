"""
Train a regression model with differential privacy.

An energy supplier wants to estimate the yearly electricity use of a home, and learns from
the meter readings of real households. The target is an amount (kWh), not a class, so the
default loss of `differentially_private_train` does not fit: pass a regression loss as
`criterion`. The script also shows why the target has to be scaled first.

Run:       python examples/privacy/dp_regression.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from secureml import differentially_private_train

EPSILON = 3.0
DELTA = 1e-5  # Keep this well below 1 / number of households
FEATURES = ["residents", "floor_area", "electric_heating", "solar_panels"]
MAX_KWH = 15_000  # A public limit chosen in advance, not the maximum of the data


def make_households(rows: int, seed: int) -> pd.DataFrame:
    """Invent households whose use depends on size, residents, heating and solar panels."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "residents": rng.integers(1, 7, rows),
            "floor_area": rng.normal(100, 30, rows).clip(25, 220).round(),
            "electric_heating": rng.integers(0, 2, rows),
            "solar_panels": rng.integers(0, 2, rows),
        }
    )
    kwh = 600 + 550 * data["residents"] + 12 * data["floor_area"]
    kwh += data["electric_heating"] * 25 * data["floor_area"]
    kwh -= 1200 * data["solar_panels"]
    data["kwh"] = (kwh + rng.normal(0, 400, rows)).clip(200, MAX_KWH).round()
    return data


def scale_features(data: pd.DataFrame) -> pd.DataFrame:
    """Scale with fixed limits: statistics of the data would leak outside the budget."""
    scaled = data.copy()
    scaled["residents"] = data["residents"] / 3 - 1
    scaled["floor_area"] = data["floor_area"] / 100 - 1
    return scaled


def train(data: pd.DataFrame, **kwargs) -> nn.Module:
    """Train a small network with one output, the estimated amount."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(len(FEATURES), 16), nn.Tanh(), nn.Linear(16, 1))
    return differentially_private_train(
        model=model,
        data=data,
        target_column="kwh",
        epsilon=EPSILON,
        delta=DELTA,
        epochs=15,
        batch_size=128,
        learning_rate=0.01,
        validation_split=0,  # We have a separate test set, so train on every row
        verbose=False,  # The loss per epoch is not covered by the privacy budget
        **kwargs,
    )


def predict(model: nn.Module, data: pd.DataFrame) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(data[FEATURES].to_numpy(np.float32))).numpy().ravel()


def mean_error(predicted: np.ndarray, data: pd.DataFrame) -> float:
    """Mean absolute error in kWh."""
    return float(np.abs(predicted - data["kwh"].to_numpy()).mean())


def main() -> None:
    # Opacus reminds us that its default random generator is not cryptographically secure
    # and PyTorch warns about how Opacus hooks into it. Neither matters for this demo.
    warnings.filterwarnings("ignore", message="Secure RNG turned off")
    warnings.filterwarnings("ignore", message="Full backward hook is firing")

    homes = scale_features(make_households(4000, seed=1))
    new_homes = scale_features(make_households(1000, seed=2))
    print(f"Training on {len(homes)} households with epsilon={EPSILON}, delta={DELTA}")

    # 1. The default loss is for classes, so amounts are refused instead of misread
    small_target = homes.assign(kwh=homes["kwh"] / MAX_KWH)
    try:
        train(small_target)
    except ValueError as error:
        print(f"\nDefault loss: ValueError: {error}")
    else:
        raise AssertionError("continuous targets must not be accepted as class labels")

    # 2. With raw kWh the model would have to output thousands. Clipping limits each step,
    #    so it never gets there.
    raw_model = train(homes, criterion=nn.MSELoss())
    raw_error = mean_error(predict(raw_model, new_homes), new_homes)

    # 3. Scale the target to 0..1 for training and scale the predictions back
    model = train(small_target, criterion=nn.MSELoss())
    predicted = predict(model, new_homes) * MAX_KWH
    error = mean_error(predicted, new_homes)
    baseline = mean_error(np.full(len(new_homes), new_homes["kwh"].mean()), new_homes)

    print("\nMean absolute error on 1000 new households")
    print(f"  always predict the average     {baseline:6.0f} kWh")
    print(f"  MSELoss, target in raw kWh     {raw_error:6.0f} kWh")
    print(f"  MSELoss, target scaled to 0..1 {error:6.0f} kWh")
    assert raw_error > baseline
    assert error < 0.4 * baseline

    print("\nExamples (kWh)")
    table = pd.DataFrame({"actual": new_homes["kwh"], "predicted": predicted.round()})
    print(table.head(4).astype(int).to_string(index=False))

    print("\nWhat this protects, and what it does not")
    print(f"  - Each trained model limits what it reveals about one training row (epsilon={EPSILON}).")
    print(f"    This script trained two on the same rows, so releasing both costs up to {2 * EPSILON}.")
    print("  - A household with several rows, such as one per year, is protected less.")
    print("  - Choose limits such as MAX_KWH without looking at the data.")


if __name__ == "__main__":
    main()
