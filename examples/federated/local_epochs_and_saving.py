"""Tune the local training of a federated model, save the result, and use it later.

Five shops train a model that predicts which orders will be returned. Sending the model back
and forth is the slow part between real shops, so the script compares settings of the
training that each shop does between two exchanges:

- epochs: how often a shop goes through its own data per round
- batch_size and learning_rate: how many steps that makes, and how large they are

The best model is saved with model_save_path, loaded into a new model as another program
would do it, and trained further.

Run:  python examples/federated/local_epochs_and_saving.py   (all shops run on this computer)

The order records are not exchanged, but the weights are, and those can still reveal
something about the records. See private_training.py for adding differential privacy.
"""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from secureml import federated
from secureml.federated import FederatedConfig, train_federated

SHOPS = ["shop_1", "shop_2", "shop_3", "shop_4", "shop_5"]
FEATURES = ["price", "discount", "delivery_days", "past_returns"]
TARGET = "returned"


def make_orders(rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Invented orders with features scaled to about -1..1. Late AND expensive is worst."""
    orders = pd.DataFrame(rng.uniform(-1, 1, (rows, len(FEATURES))), columns=FEATURES)
    risk = 4 * orders["price"] * orders["delivery_days"] + 2 * orders["past_returns"]
    risk += orders["discount"] + rng.logistic(scale=0.4, size=rows)
    orders[TARGET] = (risk > 0).astype(int)
    return orders


def make_model() -> torch.nn.Module:
    """The architecture. The saved file does not contain it, so keep this code with the file."""
    return torch.nn.Sequential(
        torch.nn.Linear(len(FEATURES), 16), torch.nn.ReLU(), torch.nn.Linear(16, 2)
    )


def train(model, shops, rounds, path=None, **local_training):
    """Extra keyword arguments of train_federated() go to the local training in each shop."""
    return train_federated(
        model=model,
        client_data_fn=lambda: shops,
        config=FederatedConfig(
            num_rounds=rounds, min_fit_clients=len(shops), min_available_clients=len(shops)
        ),
        model_save_path=None if path is None else str(path),
        target_column=TARGET,
        **local_training,
    )


def predict(model: torch.nn.Module, orders: pd.DataFrame) -> np.ndarray:
    """The probability that each order is returned."""
    model.eval()
    with torch.no_grad():
        outputs = model(torch.tensor(orders[FEATURES].to_numpy(np.float32)))
        return outputs.softmax(dim=1)[:, 1].numpy()


def accuracy(model: torch.nn.Module, orders: pd.DataFrame) -> float:
    return float(((predict(model, orders) > 0.5) == orders[TARGET]).mean())


def main() -> None:
    logging.getLogger("flwr").setLevel(logging.ERROR)  # hide the round-by-round log
    # Starting Ray for each of these small trainings would take minutes. Without Ray, SecureML
    # simulates the shops one after the other in this process. There is no public option for
    # that yet, so this sets an internal flag. Leave it out for large simulations.
    federated._HAS_RAY = False

    rng = np.random.default_rng(4)
    shops = {name: make_orders(200, rng) for name in SHOPS}
    test_orders = make_orders(4000, rng)

    settings = {
        "1 epoch, 4 rounds": dict(rounds=4, epochs=1, batch_size=32, learning_rate=0.01),
        "10 epochs, 4 rounds": dict(rounds=4, epochs=10, batch_size=32, learning_rate=0.01),
        "1 epoch, 40 rounds": dict(rounds=40, epochs=1, batch_size=32, learning_rate=0.01),
        "full batches": dict(rounds=4, epochs=10, batch_size=200, learning_rate=0.01),
        "small learning rate": dict(rounds=4, epochs=10, batch_size=32, learning_rate=0.0005),
    }

    with tempfile.TemporaryDirectory() as folder:
        scores, files = {}, {}
        print(f"{'setting':<21}{'exchanges':>10}{'steps per shop':>16}{'accuracy':>10}")
        for number, (name, setting) in enumerate(settings.items()):
            torch.manual_seed(1)  # Every setting starts from the same weights
            model = make_model()
            # Missing folders are created
            files[name] = Path(folder) / "models" / f"setting_{number}.pt"
            train(model, shops, path=files[name], **setting)
            scores[name] = accuracy(model, test_orders)
            steps = setting["rounds"] * setting["epochs"] * -(-200 // setting["batch_size"])
            print(f"{name:<21}{setting['rounds']:>10}{steps:>16}{scores[name]:>10.3f}")

        few, local, many, full, slow = scores.values()
        assert local > few + 0.05, "more local epochs should help when rounds are few"
        assert abs(local - many) < 0.04, "as good as many rounds, with a tenth of the exchanges"
        assert local > full + 0.02 and local > slow + 0.05
        print(
            "Here 10 local epochs replace 90% of the exchanges. That works because the shops have"
            "\nsimilar customers; if they differ, many local epochs pull the model apart"
            "\n(see non_iid_clients.py). A larger batch or smaller learning rate needs more steps."
        )

        # Another program needs the architecture and the file. weights_only=True refuses files
        # that could run code while loading.
        path = files["10 epochs, 4 rounds"]
        torch.manual_seed(99)
        restored = make_model()
        fresh_score = accuracy(restored, test_orders)
        restored.load_state_dict(torch.load(path, weights_only=True))
        restored_score = accuracy(restored, test_orders)
        print(f"\nSaved file: {path.stat().st_size} bytes")
        print(f"  new model before loading  {fresh_score:.3f}")
        print(f"  new model after loading   {restored_score:.3f}")
        assert restored_score == scores["10 epochs, 4 rounds"]

        # Training can go on from the saved weights, for example when new orders arrive.
        # The optimizer state is not saved; every round starts with a new optimizer anyway.
        unfinished = make_model()
        unfinished.load_state_dict(torch.load(files["1 epoch, 4 rounds"], weights_only=True))
        train(unfinished, shops, rounds=4, epochs=10, batch_size=32, learning_rate=0.01)
        continued = accuracy(unfinished, test_orders)
        print(f"\n'1 epoch, 4 rounds' trained further: {few:.3f} -> {continued:.3f}")
        assert continued > few + 0.05

    print("\nTo choose settings for real, compare them on data that is not used for the final score.")


if __name__ == "__main__":
    main()
