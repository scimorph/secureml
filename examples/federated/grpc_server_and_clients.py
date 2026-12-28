"""Federated training over a real network connection, with one server and two clients.

train_federated() only simulates clients. In production, every hospital runs a program of its own that
connects to a server. This script starts the three programs as separate processes on this
computer, so you can see which call belongs where:

- server:   start_federated_server(model, config)              sees weights, never records
- hospital: start_federated_client(model, data, address, ...)  keeps its records

Run:  python examples/federated/grpc_server_and_clients.py

The connection is NOT encrypted and the server accepts anybody, as start_federated_server has no
option for certificates. Between real sites, send it through a VPN or another encrypted tunnel.
"""

import logging
import multiprocessing
import socket
import tempfile
import time
from pathlib import Path

HOSPITALS = {"north": 1, "south": 2}  # Name and random seed of the data
FEATURES = 4
ROUNDS = 4
TIMEOUT = 150  # Seconds for everything together

# torch and secureml are imported in the functions that need them, so that the process that only
# starts and watches the others stays small.


def make_patients(rows, seed):
    """Invent patients: four measurements and, in the last column, whether they came back."""
    import numpy as np

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, FEATURES))
    y = (2 * x[:, 0] - x[:, 1] + rng.normal(0, 0.5, rows) > 0).astype(float)
    return np.column_stack([x, y])


def make_model():
    import torch

    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(FEATURES, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))


def accuracy(state, patients):
    import torch

    model = make_model()
    model.load_state_dict(state)
    data = torch.tensor(patients, dtype=torch.float32)
    with torch.no_grad():
        return (model(data[:, :-1]).argmax(dim=1) == data[:, -1]).float().mean().item()


def run_server(address, folder):
    """The program of the coordinator."""
    import torch
    from secureml.federated import FederatedConfig, start_federated_server

    logging.getLogger("flwr").setLevel(logging.ERROR)
    model = make_model()

    def save_weights(server_round, weights, config):
        # start_federated_server returns nothing, so save the shared weights after every round
        state = {key: torch.tensor(array) for key, array in zip(model.state_dict(), weights)}
        torch.save(state, Path(folder) / f"round_{server_round}.pt")
        return None  # No score: the server has no patients to test on

    config = FederatedConfig(
        num_rounds=ROUNDS,
        min_fit_clients=len(HOSPITALS),
        min_available_clients=len(HOSPITALS),  # Wait for both hospitals before the first round
        server_address=address,  # The default 0.0.0.0:8080 would be open to the whole network
    )
    start_federated_server(model, config, evaluate_fn=save_weights)


def run_hospital(name, address, folder):
    """The program of one hospital. It keeps trying to connect until the server is there."""
    import torch
    from secureml.federated import start_federated_client

    logging.getLogger("flwr").setLevel(logging.ERROR)
    model = make_model()  # The same architecture as on the server
    patients = make_patients(300, HOSPITALS[name])  # In reality, read from the hospital's own database
    start_federated_client(model, patients, server_address=address, epochs=3, learning_rate=0.01)
    # In the last step of each round the clients receive the new shared weights
    torch.save(model.state_dict(), Path(folder) / f"{name}.pt")


def free_address():
    """Let the system choose a free port on this computer."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{probe.getsockname()[1]}"


def run_everything(folder):
    """Start the processes, wait for them, and stop what is left after an error or a timeout."""
    address = free_address()
    # "spawn" starts clean processes and works the same way on every system
    context = multiprocessing.get_context("spawn")
    processes = {"server": context.Process(target=run_server, args=(address, folder))}
    for name in HOSPITALS:
        processes[name] = context.Process(target=run_hospital, args=(name, address, folder))

    deadline = time.monotonic() + TIMEOUT
    try:
        for process in processes.values():
            process.start()
        print(f"Server on {address}, clients: {', '.join(HOSPITALS)}")
        # If one program fails, the others would wait for it forever
        while any(process.is_alive() for process in processes.values()):
            failed = [name for name, process in processes.items() if process.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError(f"{failed[0]} stopped with an error, see its message above")
            if time.monotonic() > deadline:
                raise TimeoutError(f"not finished after {TIMEOUT} s")
            time.sleep(0.2)
    finally:
        for process in processes.values():
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(10)
    exit_codes = {name: process.exitcode for name, process in processes.items()}
    print(f"Exit codes: {exit_codes}")
    assert set(exit_codes.values()) == {0}


def main():
    with tempfile.TemporaryDirectory() as folder:
        run_everything(folder)

        import torch

        def load(name):
            return torch.load(Path(folder) / f"{name}.pt", weights_only=True)

        new_patients = make_patients(2000, seed=99)
        scores = [accuracy(load(f"round_{number}"), new_patients) for number in range(ROUNDS + 1)]
        print("\nAccuracy on new patients")
        for number, value in enumerate(scores):
            print(f"  after round {number}: {value:.3f}")
        assert scores[-1] > 0.85 and scores[-1] > scores[0] + 0.1

        final = load(f"round_{ROUNDS}")
        same = all(torch.equal(final[key], load(name)[key]) for name in HOSPITALS for key in final)
        print(f"Both hospitals ended with the final shared model: {same}")
        assert same
    print("\nThe server never received records, but weights can reveal something about them as well.")
    print("start_federated_client(..., apply_differential_privacy=True, epsilon=...) limits that.")


if __name__ == "__main__":
    main()
