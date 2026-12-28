"""Regression tests for problems that the privacy examples revealed, on the real code."""

import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import load_unpatched

torch = pytest.importorskip("torch")
pytest.importorskip("opacus")

privacy = load_unpatched("secureml.privacy")

# Opacus warns about its non-cryptographic random generator and about its backward hooks
pytestmark = pytest.mark.filterwarnings("ignore")


def _table(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    data = pd.DataFrame(x, columns=["a", "b", "c"])
    data["label"] = (x[:, 0] + x[:, 1] > 0).astype(int)
    return data


def _train(model, data, **kwargs):
    torch.manual_seed(0)
    options = {"epsilon": 5.0, "epochs": 5, "batch_size": 50, "learning_rate": 0.05, **kwargs}
    return privacy.differentially_private_train(model, data, **options)


def _accuracies(output):
    return [float(value) for value in re.findall(r"Accuracy: ([\d.]+)", output)]


def test_default_criterion_trains_a_model_with_one_output_per_class(capsys):
    data = _table()
    torch.manual_seed(0)
    model = _train(torch.nn.Linear(3, 2), data)

    with torch.no_grad():
        predicted = model(torch.tensor(data[["a", "b", "c"]].to_numpy(np.float32))).argmax(dim=1)
    assert (predicted.numpy() == data["label"]).mean() > 0.85
    printed = _accuracies(capsys.readouterr().out)
    assert len(printed) == 10 and max(printed) <= 1 and printed[-1] > 0.8


def test_default_criterion_rejects_a_single_output():
    # The cross entropy of one class is always 0, so this model would never learn
    with pytest.raises(ValueError, match="one output per class"):
        _train(torch.nn.Linear(3, 1), _table(100), epochs=1)


def test_printed_accuracy_of_a_binary_model_is_correct(capsys):
    _train(torch.nn.Linear(3, 1), _table(), criterion=torch.nn.BCEWithLogitsLoss())
    printed = _accuracies(capsys.readouterr().out)
    assert max(printed) <= 1 and printed[-1] > 0.8


def test_no_accuracy_for_regression(capsys):
    _train(torch.nn.Linear(3, 1), _table(100), criterion=torch.nn.MSELoss(), epochs=1)
    assert "Accuracy" not in capsys.readouterr().out


def test_boolean_columns_next_to_numbers():
    data = _table(100)
    data.insert(0, "flag", data["a"] > 0)
    _train(torch.nn.Linear(4, 2), data, epochs=1, verbose=False)


def test_progress_output_is_ascii(capsys):
    # Redirected output on Windows often has an encoding without Greek letters
    _train(torch.nn.Linear(3, 2), _table(100), epochs=1)
    output = capsys.readouterr().out
    assert "Privacy budget spent" in output and output.isascii()


@pytest.mark.parametrize("bad", [0.5, np.nan])
def test_labels_that_are_not_classes_are_rejected(bad):
    data = _table(100).astype(float)
    data["label"] = bad
    with pytest.raises(ValueError, match="Class labels must be integers"):
        _train(torch.nn.Linear(3, 2), data, epochs=1)


def test_importing_the_library_prints_nothing():
    code = "import secureml"
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=200)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_model_with_batch_norm_can_learn_from_table_data():
    # Opacus replaced BatchNorm1d(8) with GroupNorm(8, 8), which outputs 0 for every row
    data = _table()
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 8),
        torch.nn.Sequential(torch.nn.BatchNorm1d(8), torch.nn.ReLU()),
        torch.nn.Linear(8, 2),
    )
    trained = _train(model, data, verbose=False)

    trained.eval()
    with torch.no_grad():
        predicted = trained(torch.tensor(data[["a", "b", "c"]].to_numpy(np.float32))).argmax(dim=1)
    assert (predicted.numpy() == data["label"]).mean() > 0.8
    assert isinstance(model[1][0], torch.nn.BatchNorm1d), "the original model must not change"
