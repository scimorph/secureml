"""Tests that run a real Flower simulation, which test_federated.py replaces with mocks.

Each simulation runs in its own process because conftest.py puts a mock in place of flwr.
"""

import importlib.util
import subprocess
import sys
import textwrap

import pytest



@pytest.fixture(params=["ray", "in-process"])
def backend(request):
    if request.param == "ray" and importlib.util.find_spec("ray") is None:
        pytest.skip("Flower does not support ray on this platform and Python version")
    return request.param


SETUP = """
import copy
import functools
import flwr
import numpy as np
import torch

if BACKEND == "ray":
    # Start two Ray workers instead of one per CPU
    flwr.simulation.start_simulation = functools.partial(
        flwr.simulation.start_simulation,
        ray_init_args={"num_cpus": 2, "include_dashboard": False, "ignore_reinit_error": True},
    )

from secureml import federated
from secureml.federated import FederatedConfig, train_federated

federated._HAS_RAY = BACKEND == "ray"

torch.manual_seed(0)
rng = np.random.default_rng(0)

def data(low, high, n=128):
    x = rng.uniform(low, high, (n, 2))
    return np.column_stack([x, (x[:, 0] > 0).astype(int)])

def accuracy(model, rows):
    with torch.no_grad():
        predicted = model(torch.tensor(rows[:, :2], dtype=torch.float32)).argmax(1).numpy()
    return (predicted == rows[:, 2]).mean()

model = torch.nn.Linear(2, 2)
"""


def _run(backend, code):
    result = subprocess.run(
        [sys.executable, "-c", f"BACKEND = {backend!r}\n" + SETUP + textwrap.dedent(code)], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]


def test_returned_and_saved_model_is_trained_on_every_client(backend, tmp_path):
    # Each client only has one class, so the model is accurate only if both contribute.
    _run(backend, f"""
        path = {str(tmp_path / "model.pt")!r}
        clients = {{"client-1": data(-1, -0.1), "client-2": data(0.1, 1)}}
        with torch.no_grad():
            model.weight.zero_(); model.bias.zero_()
        result = train_federated(
            model, lambda: clients, FederatedConfig(num_rounds=3),
            learning_rate=0.05, model_save_path=path,
        )
        assert result is model
        for rows in clients.values():
            assert accuracy(model, rows) > 0.9, accuracy(model, rows)
        saved = torch.load(path)
        assert all(torch.equal(saved[k], v) for k, v in model.state_dict().items())
    """)


def test_error_when_no_client_can_train(backend):
    _run(backend, """
        bad = np.column_stack([rng.normal(size=(32, 2)), np.full(32, 7)])  # class 7 does not exist
        before = copy.deepcopy(model.state_dict())
        try:
            train_federated(model, lambda: {"a": bad, "b": bad}, FederatedConfig(num_rounds=1))
        except RuntimeError as error:
            assert "no client completed" in str(error), error
        else:
            raise AssertionError("no error raised")
        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    """)


PRIVACY_SETUP = """
import opacus
from opacus.accountants import PRVAccountant

engines = []

class RecordingEngine(opacus.PrivacyEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        engines.append(self)

opacus.PrivacyEngine = RecordingEngine

def spent(engines, delta=1e-5):
    # Everything these engines released about the same data, taken together
    accountant = PRVAccountant()
    history = [entry for engine in engines for entry in engine.accountant.history]
    noise, sample_rate, _ = history[0]
    assert all(entry[:2] == (noise, sample_rate) for entry in history)
    accountant.history = [(noise, sample_rate, sum(entry[2] for entry in history))]
    return accountant.get_epsilon(delta)
"""


def test_epsilon_covers_all_rounds():
    _run("in-process", PRIVACY_SETUP + textwrap.dedent("""
        clients = {"a": data(-1, 1), "b": data(-1, 1)}
        for rounds, epochs in [(1, 1), (6, 1), (3, 2)]:
            engines.clear()
            config = FederatedConfig(num_rounds=rounds, apply_differential_privacy=True, epsilon=3.0)
            train_federated(model, lambda: clients, config, epochs=epochs, learning_rate=0.05)
            assert len(engines) == 2 * rounds  # Clients are created anew in every round
            for client in (0, 1):
                own_engines = engines[client::2]
                steps = sum(entry[2] for engine in own_engines for entry in engine.accountant.history)
                assert steps == rounds * epochs * 4  # 128 rows in batches of 32
                assert 2.9 < spent(own_engines) <= 3.01, (rounds, epochs, spent(own_engines))
    """))


def test_client_refuses_to_exceed_its_budget():
    _run("in-process", PRIVACY_SETUP + textwrap.dedent("""
        from flwr.common import FitIns, ndarrays_to_parameters

        def client(**kwargs):
            engines.clear()
            return federated._create_pytorch_client(
                copy.deepcopy(model), data(-1, 1), apply_differential_privacy=True, epsilon=3.0, **kwargs)

        weights = ndarrays_to_parameters([v.numpy() for v in model.state_dict().values()])

        def rounds_until_refused(client, config):
            for count in range(10):
                try:
                    client.fit(FitIns(weights, config))
                except RuntimeError as error:
                    assert "privacy budget" in str(error), error
                    return count

        assert rounds_until_refused(client(), {"num_rounds": 3}) == 3     # announced by the server
        assert 2.9 < spent(engines) <= 3.01
        assert rounds_until_refused(client(num_rounds=2), {"num_rounds": 5}) == 2  # the client decides
        assert rounds_until_refused(client(), {}) == 1                    # unknown: a single round

        # A server cannot get more training by asking for more epochs later
        one = client()
        one.fit(FitIns(weights, {"num_rounds": 3}))
        one.fit(FitIns(weights, {"num_rounds": 3, "epochs": 2}))
        assert rounds_until_refused(one, {"num_rounds": 100}) == 0
    """))


def test_custom_fit_config_is_kept():
    _run("in-process", """
        server = federated._create_pytorch_server(
            model, FederatedConfig(num_rounds=4), strategy_kwargs={"on_fit_config_fn": lambda r: {"round": r}})
        assert server.strategy.on_fit_config_fn(2) == {"num_rounds": 4, "round": 2}
    """)
