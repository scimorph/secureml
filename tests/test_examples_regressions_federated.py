"""
Regression tests for problems of federated learning found while writing the examples.

They run in new processes, because conftest.py replaces Flower with a mock.
"""

import subprocess
import sys
import textwrap

SETUP = """
import numpy as np
import torch
from secureml import federated
from secureml.federated import FederatedConfig, train_federated

federated._HAS_RAY = False  # simulate in this process, which is faster
torch.manual_seed(0)
rng = np.random.default_rng(0)
x = rng.normal(size=(400, 3))
signal = x @ [0.3, -0.2, 0.1]

def train(model, y, **options):
    rows = np.column_stack([x, y])
    return train_federated(
        model, lambda: {"a": rows[:200], "b": rows[200:]}, FederatedConfig(num_rounds=5),
        epochs=5, learning_rate=0.02, **options,
    )

def predict(model):
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).numpy()
"""


def _run(code):
    result = subprocess.run(
        [sys.executable, "-c", SETUP + textwrap.dedent(code)], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]


def test_regression_targets_keep_their_decimals():
    # Targets were cut off to integers, here nearly all to 0
    _run("""
        model = train(torch.nn.Linear(3, 1), signal, loss_fn=torch.nn.MSELoss())
        assert np.mean((predict(model)[:, 0] - signal) ** 2) < 0.01 * np.var(signal)

        # A custom function gets targets of shape (n,), with their decimals
        def loss(outputs, targets):
            assert targets.shape == (len(outputs),) and targets.is_floating_point()
            return torch.nn.functional.mse_loss(outputs[:, 0], targets)
        model = train(torch.nn.Linear(3, 1), signal, loss_fn=loss)
        assert np.mean((predict(model)[:, 0] - signal) ** 2) < 0.01 * np.var(signal)
    """)


def test_binary_classifier_with_one_output():
    _run("""
        labels = (signal > 0).astype(int)
        model = torch.nn.Sequential(torch.nn.Linear(3, 1), torch.nn.Sigmoid())
        seen = []
        train(
            model, labels, loss_fn=torch.nn.BCELoss(), test_split=0.2,
            strategy_kwargs={
                "evaluate_metrics_aggregation_fn": lambda m: seen.append(m[0][1]["accuracy"]) or {}
            },
        )
        assert ((predict(model)[:, 0] > 0.5) == labels).mean() > 0.95
        assert 0.9 < seen[-1] <= 1, seen
    """)


def test_one_output_with_class_loss_is_an_error():
    # The loss over a single class is always 0, so the model was returned untrained
    _run("""
        try:
            train(torch.nn.Linear(3, 1), (signal > 0).astype(int))
        except RuntimeError as error:
            assert "no client completed" in str(error), error
        else:
            raise AssertionError("an untrained model was returned")
    """)
