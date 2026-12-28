"""
Watch private training with a validation split, stop it early, and know what that costs.

`differentially_private_train` can hold back rows (`validation_split`), stop when the loss on
them no longer improves (`early_stopping_patience`) and print the progress (`verbose`). The
script shows how these options behave, and a trap: epsilon covers the training rows only. The
held-back rows decide when to stop, and nothing hides that influence.

Run:       python examples/privacy/validation_and_early_stopping.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import copy
import io
import re
import warnings
from contextlib import redirect_stdout

import numpy as np
import torch
from torch import nn

from secureml import differentially_private_train

ROWS, EPOCHS, EPSILON, DELTA = 2500, 15, 3.0, 1e-5
SPLIT = 0.2
LEARNING_RATE = 0.1


def make_visits(rows, seed):
    """Invented patients: six measurements, and whether the patient missed an appointment."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 6))
    missed = x[:, 0] - 0.8 * x[:, 1] + rng.logistic(size=rows) > 0
    return np.column_stack([x, missed]).astype(np.float32)


def train(model, data, **options):
    """Train a copy of the model and return it with everything that the library printed."""
    printed = io.StringIO()
    torch.manual_seed(5)  # the same split, batches and noise in every run
    with redirect_stdout(printed):
        trained = differentially_private_train(
            model=copy.deepcopy(model), data=data, epsilon=EPSILON, delta=DELTA,
            epochs=EPOCHS, batch_size=100, learning_rate=LEARNING_RATE,
            optimizer=torch.optim.SGD, **options,
        )
    return trained, printed.getvalue()


def validation_rows():
    """The rows that the library holds back: it shuffles first, with the seed set in train()."""
    torch.manual_seed(5)
    return torch.randperm(ROWS)[: int(ROWS * SPLIT)].numpy()


def accuracy(model, data):
    with torch.no_grad():
        predicted = model(torch.from_numpy(data[:, :-1])).argmax(dim=1).numpy()
    return float((predicted == data[:, -1]).mean())


def epochs_run(log):
    # The epoch that triggers early stopping is trained, but its losses are not printed
    return log.count(" - Loss:") + log.count("Early stopping")


def spent(log):
    return float(re.search(r"epsilon = ([\d.]+)", log).group(1))


def same_weights(first, second):
    return all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))


def main():
    # Opacus and PyTorch warn about the random generator, hooks and a loose bound
    for message in ("Secure RNG turned off", "Full backward hook is firing", "Optimal order is"):
        warnings.filterwarnings("ignore", message=message)
    data, test = make_visits(ROWS, seed=1), make_visits(3000, seed=2)
    torch.manual_seed(0)
    model = nn.Linear(6, 2)

    print("1. With and without early stopping")
    full, full_log = train(model, data, validation_split=SPLIT)
    stopped, stopped_log = train(model, data, validation_split=SPLIT, early_stopping_patience=3)
    for name, trained, log in (("all epochs", full, full_log), ("patience 3", stopped, stopped_log)):
        print(f"   {name}: {epochs_run(log):2} epochs, epsilon spent {spent(log):.2f}, "
              f"test accuracy {accuracy(trained, test):.3f}")
    assert epochs_run(stopped_log) < epochs_run(full_log) == EPOCHS
    assert spent(stopped_log) < spent(full_log) <= EPSILON + 0.01
    print("   The noise was chosen for all epochs, so stopping early leaves budget unused.")
    print("   You get the weights of the best epoch, but the epochs after it are paid for as well.")
    print("   Fewer epochs from the start would have needed less noise per step.")

    print("\n2. The last lines of what verbose=True prints")
    for line in stopped_log.strip().splitlines()[-3:]:
        print("   " + line)
    print("   Loss and accuracy are calculated without noise. Keep these lines internal.")
    print("   verbose=False prints nothing.")

    print("\n3. The validation rows influence the result, outside the budget")
    changed = data.copy()
    held_back = validation_rows()
    changed[held_back, -1] = 1 - changed[held_back, -1]  # only validation labels differ
    other, other_log = train(model, changed, validation_split=SPLIT, early_stopping_patience=3)
    print(f"   original validation labels: stopped after {epochs_run(stopped_log)} epochs, accuracy {accuracy(stopped, test):.3f}")
    print(f"   flipped validation labels:  stopped after {epochs_run(other_log)} epochs, accuracy {accuracy(other, test):.3f}")
    assert not same_weights(stopped, other)
    # Without early stopping the validation rows are only printed about, not used
    unused, _ = train(model, changed, validation_split=SPLIT)
    assert same_weights(full, unused)
    print("   The training rows and the noise were identical, yet the models differ. If the held-back")
    print("   people need protection too, use public or synthetic rows to decide when to stop.")

    print("\n4. Options without an effect")
    in_order, quiet_log = train(model, data, validation_split=SPLIT, shuffle=False, verbose=False)
    assert quiet_log == ""
    assert same_weights(full, in_order)
    print("   shuffle=False: same model. Every batch is a new random sample, as the epsilon")
    print("   calculation requires, whatever you ask for.")
    _, no_split_log = train(model, data, validation_split=0, early_stopping_patience=3)
    assert epochs_run(no_split_log) == EPOCHS
    print("   early_stopping_patience with validation_split=0: all epochs run, without a warning.")


if __name__ == "__main__":
    main()
