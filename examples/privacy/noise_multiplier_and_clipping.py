"""
Set the noise and the clipping limit yourself, and work out the epsilon that results.

Differentially private training clips the gradient of every row to `max_grad_norm` and adds
noise with a standard deviation of noise_multiplier * max_grad_norm. Usually you give
`differentially_private_train` an epsilon and it finds the noise. If you pass a
`noise_multiplier` instead, the epsilon argument is ignored, so you have to calculate the
guarantee. This script does that with an Opacus accountant and checks it against the library.

Run:       python examples/privacy/noise_multiplier_and_clipping.py
Requires:  PyTorch and Opacus (both are installed with SecureML)
"""

import io
import math
import re
import warnings
from contextlib import redirect_stdout

import numpy as np
import torch
from opacus.accountants import PRVAccountant
from opacus.accountants.utils import get_noise_multiplier
from torch import nn

from secureml import differentially_private_train

ROWS, BATCH_SIZE, EPOCHS = 3000, 100, 8
DELTA = 1e-5  # well below 1 / ROWS


def make_data(rows, seed):
    """Ten invented measurements per person and a label that depends on three of them."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 10))
    score = 1.5 * x[:, 0] - x[:, 1] + 0.8 * x[:, 2] + rng.logistic(size=rows)
    return np.column_stack([x, score > 0]).astype(np.float32)


def batches_per_epoch(rows):
    return math.ceil(rows / BATCH_SIZE)


def epsilon_for(noise_multiplier, rows=ROWS, epochs=EPOCHS):
    """
    Epsilon after training. It depends on the noise, on the chance of a row to be in a batch
    and on the number of steps. The data, the model and max_grad_norm play no part.
    """
    accountant = PRVAccountant()  # the one the library uses. RDPAccountant gives looser bounds
    batches = batches_per_epoch(rows)
    for _ in range(epochs * batches):
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=1 / batches)
    return accountant.get_epsilon(DELTA)


def train(data, test, noise_multiplier, max_grad_norm):
    """Return the accuracy on the test rows and the epsilon that the library reports."""
    torch.manual_seed(0)
    printed = io.StringIO()
    with redirect_stdout(printed):  # the library only prints the epsilon it spent
        model = differentially_private_train(
            model=nn.Linear(10, 2),
            data=data,
            epsilon=0.001,  # ignored, because a noise_multiplier is given
            delta=DELTA,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=0.5,
            optimizer=torch.optim.SGD,
            validation_split=0,  # a validation split would leave fewer rows and raise epsilon
        )
    reported = float(re.search(r"epsilon = ([\d.]+)", printed.getvalue()).group(1))
    with torch.no_grad():
        predicted = model(torch.from_numpy(test[:, :-1])).argmax(dim=1).numpy()
    return float((predicted == test[:, -1]).mean()), reported


def main():
    # Opacus and PyTorch warn about the random generator, hooks and a loose bound. The noise comes from
    # PyTorch's ordinary generator, as differentially_private_train has no option for Opacus' secure mode.
    for message in ("Secure RNG turned off", "Full backward hook is firing", "Optimal order is"):
        warnings.filterwarnings("ignore", message=message)
    data, test = make_data(ROWS, seed=1), make_data(3000, seed=2)

    print("1. More noise, smaller epsilon (max_grad_norm = 1)")
    print("   noise_multiplier  epsilon (ours)  epsilon (library)  accuracy")
    epsilons = []
    for noise in (0.5, 1.0, 2.0, 8.0):
        accuracy, reported = train(data, test, noise, max_grad_norm=1.0)
        epsilons.append(epsilon_for(noise))
        print(f"   {noise:16}  {epsilons[-1]:14.3f}  {reported:17.3f}  {accuracy:8.3f}")
        assert abs(epsilons[-1] - reported) < 0.01, "our accounting differs from the library's"
    assert epsilons == sorted(epsilons, reverse=True)

    print("   An epsilon near 20 is hardly a guarantee, although the accuracy looks the same.")

    print("\n2. The clipping limit changes the accuracy, not epsilon (noise_multiplier = 1)")
    print("   max_grad_norm  epsilon (library)  noise added to the sum  accuracy")
    by_limit = {}
    for limit in (0.01, 0.1, 1.0, 10.0, 100.0):
        by_limit[limit] = train(data, test, 1.0, max_grad_norm=limit)
        accuracy, reported = by_limit[limit]
        print(f"   {limit:13}  {reported:17.3f}  {limit:22}  {accuracy:8.3f}")
    assert len({reported for _, reported in by_limit.values()}) == 1
    assert by_limit[1.0][0] > max(by_limit[0.01][0], by_limit[100.0][0])
    print("   Too low: hardly anything is left of the gradients, so the model learns slowly.")
    print("   Too high: nothing is clipped, but the noise grows with the limit.")

    print("\n3. The same noise is worth less with fewer rows or more epochs")
    base = epsilon_for(1.0)
    fewer_rows, more_epochs = epsilon_for(1.0, rows=500), epsilon_for(1.0, epochs=40)
    print(f"   {ROWS} rows, {EPOCHS} epochs:  epsilon {base:.2f}")
    print(f"   500 rows, {EPOCHS} epochs:   epsilon {fewer_rows:.2f}")
    print(f"   {ROWS} rows, 40 epochs: epsilon {more_epochs:.2f}")
    assert base < min(fewer_rows, more_epochs)

    print("\n4. The other way round: the noise needed for a target epsilon")
    for target in (1.0, 3.0):
        noise = get_noise_multiplier(
            target_epsilon=target, target_delta=DELTA, accountant="prv",
            sample_rate=1 / batches_per_epoch(ROWS), epochs=EPOCHS,
        )
        print(f"   epsilon {target}: noise_multiplier {noise:.2f} (gives {epsilon_for(noise):.3f})")
        assert epsilon_for(noise) <= target

    print("\nTrying several settings on the same rows spends budget each time. Tune on synthetic or")
    print("public data, or count every run.")


if __name__ == "__main__":
    main()
