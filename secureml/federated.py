"""
Federated learning functionality for SecureML.

This module provides tools for training machine learning models in a federated 
setting using Flower, where data remains distributed across multiple clients
without being centralized.
"""

from typing import Any, Callable, Dict, Optional, Tuple, Union
import functools
import importlib.util
import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from secureml.privacy import _check_outputs_for_criterion, _count_correct, _to_torch_tensors

logger = logging.getLogger(__name__)

# Placeholder for optional imports
_HAS_FLOWER = False
_HAS_PYTORCH = False
_HAS_TENSORFLOW = False
_HAS_SKLEARN = False

# Try importing Flower
try:
    import flwr as fl
    from flwr.common import EvaluateIns, EvaluateRes, FitIns, FitRes, Parameters
    from flwr.server.client_proxy import ClientProxy
    _HAS_FLOWER = True
except ImportError:
    pass

# Flower simulations use Ray, which is not available for every platform
_HAS_RAY = importlib.util.find_spec("ray") is not None

# Try importing PyTorch
try:
    import torch
    _HAS_PYTORCH = True
except ImportError:
    pass

# Try importing TensorFlow
try:
    import tensorflow as tf
    _HAS_TENSORFLOW = True
except ImportError:
    pass

# Try importing scikit-learn
try:
    from sklearn.model_selection import train_test_split
    _HAS_SKLEARN = True
except ImportError:
    pass


class FederatedConfig:
    """
    Configuration options for federated learning.
    """

    def __init__(
        self,
        num_rounds: int = 3,
        fraction_fit: float = 1.0,
        min_fit_clients: int = 2,
        min_available_clients: int = 2,
        server_address: str = "0.0.0.0:8080",
        use_secure_aggregation: bool = False,
        apply_differential_privacy: bool = False,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        # Weight update configuration
        weight_update_strategy: str = "direct",  # Options: "direct", "ema", "momentum"
        weight_mixing_rate: float = 1.0,  # Weight for new parameters (0.0 to 1.0)
        weight_momentum: float = 0.9,  # Momentum coefficient for momentum strategy
        warmup_rounds: int = 0,  # Number of warmup rounds with lower mixing rates
        apply_weight_constraints: bool = False,  # Whether to constrain weight updates
        max_weight_change: float = 0.2,  # Maximum relative change in weights (if constraints applied)
        **kwargs: Any,
    ):
        """
        Initialize federated learning configuration.

        Args:
            num_rounds: Number of federated training rounds
            fraction_fit: Fraction of clients used for training in each round
            min_fit_clients: Minimum number of clients for training
            min_available_clients: Minimum number of available clients to start round
            server_address: Server address in the format 'host:port'
            use_secure_aggregation: Whether to use secure aggregation protocol
            apply_differential_privacy: Whether to apply differential privacy
            epsilon: Privacy budget of each client for all training rounds together
                (if differential privacy is enabled)
            delta: Privacy failure probability for differential privacy (if enabled)
            weight_update_strategy: Strategy for weight updates ("direct", "ema", "momentum")
            weight_mixing_rate: Weight for new parameters in mixing strategies
            weight_momentum: Momentum coefficient for momentum strategy
            warmup_rounds: Number of warmup rounds with gradual mixing rates
            apply_weight_constraints: Whether to constrain weight updates
            max_weight_change: Maximum relative change allowed in weights
            **kwargs: Additional parameters for specific federated learning setups
        """
        self.num_rounds = num_rounds
        self.fraction_fit = fraction_fit
        self.min_fit_clients = min_fit_clients
        self.min_available_clients = min_available_clients
        self.server_address = server_address
        self.use_secure_aggregation = use_secure_aggregation
        self.apply_differential_privacy = apply_differential_privacy
        self.epsilon = epsilon
        self.delta = delta
        
        # Weight update configurations
        self.weight_update_strategy = weight_update_strategy
        self.weight_mixing_rate = weight_mixing_rate
        self.weight_momentum = weight_momentum
        self.warmup_rounds = warmup_rounds
        self.apply_weight_constraints = apply_weight_constraints
        self.max_weight_change = max_weight_change
        
        self.extra_kwargs = kwargs


def train_federated(
    model: Any,
    client_data_fn: Callable[[], Dict[str, Union[pd.DataFrame, np.ndarray]]],
    config: Optional[FederatedConfig] = None,
    framework: str = "auto",
    model_save_path: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """
    Train a model using federated learning with Flower.

    This function sets up a federated learning simulation where the model
    is trained across multiple clients without centralizing the data.

    Args:
        model: The model architecture to train (must be compatible with chosen framework)
        client_data_fn: A function that returns a dictionary mapping client IDs to 
                       their local datasets
        config: Configuration for federated learning
        framework: ML framework to use ('pytorch', 'tensorflow', or 'auto' to detect)
        model_save_path: Path to save the final federated model
        **kwargs: Additional parameters passed to client and server setup functions.
                 For PyTorch these include loss_fn (default: CrossEntropyLoss, which needs
                 one output per class; for regression pass torch.nn.MSELoss()), optimizer
                 (a class), learning_rate, batch_size and epochs

    Returns:
        The trained federated model. This is the model passed in, updated in place.

    Raises:
        ImportError: If Flower or required ML framework is not installed
        ValueError: If the framework is not supported or cannot be detected
        RuntimeError: If no training round produced an updated model
    """
    if not _HAS_FLOWER:
        raise ImportError(
            "Flower is not installed. Please install it with 'pip install flwr'."
        )

    # Set default configuration if not provided
    if config is None:
        config = FederatedConfig()

    # Determine which framework to use
    if framework == "auto":
        framework = _detect_framework(model)

    # Get the client data
    client_datasets = client_data_fn()

    # Client and server builder functions
    if framework == "pytorch":
        if not _HAS_PYTORCH:
            raise ImportError(
                "PyTorch is required for PyTorch models. "
                "Please install it with 'pip install torch'."
            )
        client_fn = _create_pytorch_client_fn(model, client_datasets, config, **kwargs)
        server = _create_pytorch_server(model, config, **kwargs)

    elif framework == "tensorflow":
        if not _HAS_TENSORFLOW:
            raise ImportError(
                "TensorFlow is required for TensorFlow models. "
                "Please install it with 'pip install tensorflow'."
            )
        client_fn = _create_tensorflow_client_fn(model, client_datasets, config, **kwargs)
        server = _create_tensorflow_server(model, config, **kwargs)

    else:
        raise ValueError(
            f"Unsupported framework: {framework}. "
            f"Supported frameworks are 'pytorch' and 'tensorflow'."
        )

    # Flower drops the strategy's reference to these once training starts
    initial_parameters = server.strategy.initial_parameters

    # Start simulation
    if _HAS_RAY:
        fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=len(client_datasets),
            server=server,
            config=fl.server.ServerConfig(num_rounds=config.num_rounds),
        )
    else:
        _simulate_in_process(client_fn, len(client_datasets), server, config.num_rounds)

    _load_trained_parameters(model, server, initial_parameters, framework)

    # Save the trained model if path is provided
    if model_save_path is not None:
        _save_model(model, model_save_path, framework)

    return model


def start_federated_server(
    model: Any,
    config: Optional[FederatedConfig] = None,
    framework: str = "auto",
    **kwargs: Any,
) -> None:
    """
    Start a Flower federated learning server.

    This function starts a server that coordinates the federated learning process
    among connected clients.

    Args:
        model: The initial model architecture to distribute
        config: Configuration for federated learning
        framework: ML framework to use ('pytorch', 'tensorflow', or 'auto' to detect)
        **kwargs: Additional parameters for specific server configurations

    Raises:
        ImportError: If Flower or required ML framework is not installed
        ValueError: If the framework is not supported or cannot be detected
    """
    if not _HAS_FLOWER:
        raise ImportError(
            "Flower is not installed. Please install it with 'pip install flwr'."
        )

    # Set default configuration if not provided
    if config is None:
        config = FederatedConfig()

    # Determine which framework to use
    if framework == "auto":
        framework = _detect_framework(model)

    # Create the appropriate server
    if framework == "pytorch":
        if not _HAS_PYTORCH:
            raise ImportError(
                "PyTorch is required for PyTorch models. "
                "Please install it with 'pip install torch'."
            )
        server = _create_pytorch_server(model, config, **kwargs)

    elif framework == "tensorflow":
        if not _HAS_TENSORFLOW:
            raise ImportError(
                "TensorFlow is required for TensorFlow models. "
                "Please install it with 'pip install tensorflow'."
            )
        server = _create_tensorflow_server(model, config, **kwargs)

    else:
        raise ValueError(
            f"Unsupported framework: {framework}. "
            f"Supported frameworks are 'pytorch' and 'tensorflow'."
        )

    # Start the server
    fl.server.start_server(
        server_address=config.server_address,
        server=server,
        config=fl.server.ServerConfig(
            num_rounds=config.num_rounds
        )
    )


def start_federated_client(
    model: Any,
    data: Union[pd.DataFrame, np.ndarray],
    server_address: str,
    framework: str = "auto",
    apply_differential_privacy: bool = False,
    epsilon: float = 1.0,
    delta: float = 1e-5,
    **kwargs: Any,
) -> None:
    """
    Start a Flower federated learning client.

    This function starts a client that participates in the federated learning process
    by training the model on local data and sending the updates to the server.

    Args:
        model: The model architecture to train locally
        data: The local training data
        server_address: Address of the federated learning server (host:port)
        framework: ML framework to use ('pytorch', 'tensorflow', or 'auto' to detect)
        apply_differential_privacy: Whether to apply differential privacy to local updates
        epsilon: Privacy budget for all training rounds together (if differential privacy
            is enabled). With PyTorch, the client stops training once it is used up.
        delta: Privacy failure probability for differential privacy (if enabled)
        **kwargs: Additional parameters for specific client configurations, such as
            epochs (local epochs per round) and num_rounds (number of rounds to spread the
            privacy budget over; by default the number that the server announces)

    Raises:
        ImportError: If Flower or required ML framework is not installed
        ValueError: If the framework is not supported or cannot be detected
    """
    if not _HAS_FLOWER:
        raise ImportError(
            "Flower is not installed. Please install it with 'pip install flwr'."
        )

    # Determine which framework to use
    if framework == "auto":
        framework = _detect_framework(model)

    # Create and start the appropriate client
    if framework == "pytorch":
        if not _HAS_PYTORCH:
            raise ImportError(
                "PyTorch is required for PyTorch models. "
                "Please install it with 'pip install torch'."
            )
        client = _create_pytorch_client(
            model, 
            data, 
            apply_differential_privacy=apply_differential_privacy,
            epsilon=epsilon,
            delta=delta,
            **kwargs
        )

    elif framework == "tensorflow":
        if not _HAS_TENSORFLOW:
            raise ImportError(
                "TensorFlow is required for TensorFlow models. "
                "Please install it with 'pip install tensorflow'."
            )
        client = _create_tensorflow_client(
            model, 
            data, 
            apply_differential_privacy=apply_differential_privacy,
            epsilon=epsilon,
            delta=delta,
            **kwargs
        )
    else:
        raise ValueError(
            f"Unsupported framework: {framework}. "
            f"Supported frameworks are 'pytorch' and 'tensorflow'."
        )

    # Start the client
    fl.client.start_client(server_address=server_address, client=client)


def _simulate_in_process(
    client_fn: Callable[[str], 'fl.client.Client'],
    num_clients: int,
    server: 'fl.server.Server',
    num_rounds: int,
) -> None:
    """
    Run a federated learning simulation in this process, one client at a time.

    This replaces Flower's simulation where Ray is not available.

    Args:
        client_fn: Function that creates a client based on its ID
        num_clients: Number of clients to simulate
        server: The Flower server that coordinates the training
        num_rounds: Number of federated training rounds
    """

    class InProcessClientProxy(ClientProxy):
        def _call(self, method: str, ins: Any) -> Any:
            # Like Flower's simulation, create the client anew for every call
            try:
                return getattr(client_fn(self.cid), method)(ins)
            except Exception:
                # Flower counts failed clients but does not report their errors
                logger.exception("Client %s failed in '%s'", self.cid, method)
                raise

        def get_properties(self, ins: Any, timeout: Any, group_id: Any) -> Any:
            return self._call("get_properties", ins)

        def get_parameters(self, ins: Any, timeout: Any, group_id: Any) -> Any:
            return self._call("get_parameters", ins)

        def fit(self, ins: Any, timeout: Any, group_id: Any) -> Any:
            return self._call("fit", ins)

        def evaluate(self, ins: Any, timeout: Any, group_id: Any) -> Any:
            return self._call("evaluate", ins)

        def reconnect(self, ins: Any, timeout: Any, group_id: Any) -> Any:
            return fl.common.DisconnectRes(reason="")

    for cid in range(num_clients):
        server.client_manager().register(InProcessClientProxy(str(cid)))
    server.set_max_workers(1)
    server.fit(num_rounds=num_rounds, timeout=None)


def _load_trained_parameters(
    model: Any, server: Any, initial_parameters: Any, framework: str
) -> None:
    """
    Copy the global parameters aggregated by a Flower server into the model.

    Args:
        model: The model to update in place
        server: The Flower server, after training has finished
        initial_parameters: The parameters that the server started from
        framework: Framework of the model ('pytorch' or 'tensorflow')

    Raises:
        RuntimeError: If no training round produced an updated model
    """
    # Flower only replaces the parameters after a round with successful clients
    if server.parameters is initial_parameters:
        raise RuntimeError(
            "Federated training did not update the model because no client completed "
            "a training round. See the client errors logged above."
        )

    weights = fl.common.parameters_to_ndarrays(server.parameters)
    if framework == "pytorch":
        with torch.no_grad():
            for tensor, weight in zip(model.state_dict().values(), weights):
                tensor.copy_(torch.as_tensor(weight))
    else:
        for variable, weight in zip(model.weights, weights):
            variable.assign(weight)


def _get_client_dataset(
    client_datasets: Dict[str, Union[pd.DataFrame, np.ndarray]], cid: str
) -> Union[pd.DataFrame, np.ndarray]:
    """
    Get the dataset of a client.

    Flower numbers simulated clients "0", "1", ..., whatever the keys of the
    datasets are, so numeric IDs refer to the position of the dataset.
    """
    if cid.isdigit() and int(cid) < len(client_datasets):
        return list(client_datasets.values())[int(cid)]
    return client_datasets[cid]


def _detect_framework(model: Any) -> str:
    """
    Detect which ML framework the model is built with.

    Args:
        model: The model to detect the framework for

    Returns:
        The detected framework ('pytorch' or 'tensorflow')

    Raises:
        ValueError: If the framework cannot be detected
    """
    # Check for PyTorch
    if _HAS_PYTORCH and isinstance(model, torch.nn.Module):
        return "pytorch"

    # Check for TensorFlow
    if _HAS_TENSORFLOW and (
        isinstance(model, tf.keras.Model) or isinstance(model, tf.Module)
    ):
        return "tensorflow"

    # If we got here, we couldn't detect the framework
    raise ValueError(
        "Could not detect the model framework. "
        "Please specify the framework manually."
    )


@functools.lru_cache
def _get_noise_multiplier(
    epsilon: float, delta: float, sample_rate: float, epochs: int
) -> float:
    """
    Get the noise that keeps private training within the privacy budget.

    This takes seconds, and simulations need the same value for every client and round.
    """
    from opacus.accountants.utils import get_noise_multiplier

    return get_noise_multiplier(
        target_epsilon=epsilon,
        target_delta=delta,
        sample_rate=sample_rate,
        epochs=epochs,
        accountant="prv",
    )


def _float_target_losses() -> Tuple[type, ...]:
    """Get the loss classes that compare a model with one output with float targets."""
    return (
        torch.nn.BCELoss,
        torch.nn.BCEWithLogitsLoss,
        torch.nn.MSELoss,
        torch.nn.L1Loss,
        torch.nn.SmoothL1Loss,
        torch.nn.HuberLoss,
    )


def _to_pytorch_tensors(x: np.ndarray, y: np.ndarray, loss_fn: Any) -> Tuple[Any, Any]:
    """
    Convert features and targets to tensors in the form that the loss expects.

    Regression and binary losses get float targets of shape (n, 1), like the output of
    the model. Other losses, including custom functions, get targets of shape (n,): integer
    class labels, or floats if the targets have decimals, which would otherwise be cut off.
    """
    if isinstance(loss_fn, (*_float_target_losses(), torch.nn.CrossEntropyLoss, torch.nn.NLLLoss)):
        return _to_torch_tensors(x, y, loss_fn)
    features = torch.tensor(np.asarray(x, dtype=np.float32))
    labels = np.asarray(y, dtype=np.float64)
    if np.array_equal(labels, np.round(labels)):
        return features, torch.tensor(labels).long()
    return features, torch.tensor(labels, dtype=torch.float32)


def _create_pytorch_client(
    model: Any,
    data: Union[pd.DataFrame, np.ndarray],
    apply_differential_privacy: bool = False,
    epsilon: float = 1.0,
    delta: float = 1e-5,
    **kwargs: Any,
) -> 'fl.client.Client':
    """
    Create a Flower client for PyTorch models.
    
    Args:
        model: PyTorch model
        data: Local training data
        apply_differential_privacy: Whether to apply DP to local training
        epsilon: Privacy budget
        delta: Privacy delta
        **kwargs: Additional parameters
        
    Returns:
        A Flower client instance
    """
    if not _HAS_PYTORCH:
        raise ImportError("PyTorch is required but not installed.")

    try:
        from flwr.client import NumPyClient
    except ImportError:
        raise ImportError("Flower is required but not installed.")

    # Split data into train/test if needed
    train_data = data
    test_data = None
    if "test_data" in kwargs:
        test_data = kwargs["test_data"]
    elif kwargs.get("test_split", 0.0) > 0:
        # Use stratified split for classification tasks
        test_split = kwargs.get("test_split", 0.0)
        
        if isinstance(data, pd.DataFrame):
            # Get target column
            target_col = kwargs.get("target_column")
            
            if target_col is not None and target_col in data.columns:
                y = data[target_col]
                stratify = y if _HAS_SKLEARN else None
                
                if stratify is not None:
                    # Use scikit-learn's stratified split
                    train_data, test_data = train_test_split(
                        data, 
                        test_size=test_split,
                        stratify=stratify,
                        random_state=kwargs.get("random_state", 42)
                    )
                else:
                    # Fallback to simple split if sklearn not available
                    split_idx = int(len(data) * (1 - test_split))
                    train_data = data.iloc[:split_idx]
                    test_data = data.iloc[split_idx:]
            else:
                # Assume last column is target for stratification
                y = data.iloc[:, -1]
                stratify = y if _HAS_SKLEARN else None
                
                if stratify is not None:
                    # Use scikit-learn's stratified split
                    train_data, test_data = train_test_split(
                        data, 
                        test_size=test_split,
                        stratify=stratify,
                        random_state=kwargs.get("random_state", 42)
                    )
                else:
                    # Fallback to simple split if sklearn not available
                    split_idx = int(len(data) * (1 - test_split))
                    train_data = data.iloc[:split_idx]
                    test_data = data.iloc[split_idx:]
        else:  # numpy array
            # Assume last column is target for stratification
            y = data[:, -1]
            stratify = y if _HAS_SKLEARN else None
            
            if stratify is not None:
                # Use scikit-learn's stratified split
                train_data, test_data = train_test_split(
                    data, 
                    test_size=test_split,
                    stratify=stratify,
                    random_state=kwargs.get("random_state", 42)
                )
            else:
                # Fallback to simple split if sklearn not available
                split_idx = int(len(data) * (1 - test_split))
                train_data = data[:split_idx]
                test_data = data[split_idx:]

    # Convert data to PyTorch format if needed
    x_train, y_train = _prepare_data_for_pytorch(train_data, **kwargs)
    x_test, y_test = (None, None) if test_data is None else _prepare_data_for_pytorch(test_data, **kwargs)

    # Setup for differential privacy if requested
    if apply_differential_privacy:
        try:
            from opacus import PrivacyEngine
            from opacus.validators import ModuleValidator
        except ImportError:
            raise ImportError(
                "Opacus is required for differential privacy with PyTorch. "
                "Please install it with 'pip install opacus'."
            )

        if not ModuleValidator.is_valid(model):
            model = ModuleValidator.fix(model)

    # Setup loss function
    loss_fn = kwargs.get("loss_fn", torch.nn.CrossEntropyLoss())

    # Create a PyTorch DataLoader
    batch_size = kwargs.get("batch_size", 32)
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*_to_pytorch_tensors(x_train, y_train, loss_fn)),
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = None
    if x_test is not None and y_test is not None:
        test_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(*_to_pytorch_tensors(x_test, y_test, loss_fn)),
            batch_size=batch_size,
            shuffle=False
        )

    # Create optimizer
    optimizer_class = kwargs.get("optimizer", torch.optim.Adam)
    optimizer = optimizer_class(model.parameters(), lr=kwargs.get("learning_rate", 0.001))

    # Epochs that the privacy budget still allows, or None before private training starts
    remaining_epochs: Optional[int] = None

    def spend_privacy_budget(local_epochs: int, config: Dict[str, Any]) -> None:
        """
        Reserve privacy budget for the epochs of one round.

        The noise is chosen in the first round, when the number of rounds is known, so
        that epsilon covers all rounds together. Training beyond that is refused.
        """
        nonlocal model, optimizer, train_loader, remaining_epochs
        if remaining_epochs is None:
            num_rounds = int(kwargs.get("num_rounds") or config.get("num_rounds", 1))
            remaining_epochs = num_rounds * local_epochs
            model.train()  # Opacus only accepts models in training mode
            model, optimizer, train_loader = PrivacyEngine().make_private(
                module=model,
                optimizer=optimizer,
                data_loader=train_loader,
                noise_multiplier=_get_noise_multiplier(
                    epsilon, delta, 1 / len(train_loader), remaining_epochs
                ),
                max_grad_norm=kwargs.get("max_grad_norm", 1.0),
            )
        if local_epochs > remaining_epochs:
            raise RuntimeError(
                f"The privacy budget (epsilon={epsilon}) is used up, so this client does not "
                "train further. If the server does not announce its number of rounds, "
                "pass num_rounds to start_federated_client."
            )
        remaining_epochs -= local_epochs

    # Get weight update configuration from kwargs or use defaults
    weight_update_strategy = kwargs.get("weight_update_strategy", "direct")
    weight_mixing_rate = kwargs.get("weight_mixing_rate", 1.0)
    weight_momentum = kwargs.get("weight_momentum", 0.9)
    apply_weight_constraints = kwargs.get("apply_weight_constraints", False)
    max_weight_change = kwargs.get("max_weight_change", 0.2)
    round_number = [0]  # Use a list to make it mutable in the closure
    previous_weights = {}  # Store previous weights for momentum
    
    # Create the NumPyClient
    class PytorchClient(NumPyClient):
        def get_parameters(self, config):
            """Get model parameters as a list of NumPy arrays."""
            return [val.cpu().numpy() for _, val in model.state_dict().items()]

        def set_parameters(self, parameters):
            """
            Set model parameters with sophisticated update strategies.
            
            Supports different weight update strategies:
            - direct: Directly set new weights
            - ema: Exponential moving average of weights
            - momentum: Use momentum for smoother updates
            
            Also supports:
            - Warm-up periods with increasing mixing rates
            - Weight change constraints to prevent large updates
            """
            # Get model state dict keys
            keys = list(model.state_dict().keys())
            
            # Initialize state_dict with current values
            current_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
            
            # Calculate adaptive mixing rate for warm-up
            current_mixing_rate = weight_mixing_rate
            warmup_rounds = kwargs.get("warmup_rounds", 0)
            if warmup_rounds > 0 and round_number[0] < warmup_rounds:
                # Gradually increase mixing rate during warm-up
                current_mixing_rate = weight_mixing_rate * (round_number[0] + 1) / (warmup_rounds + 1)
            
            # Prepare new state dict
            new_state_dict = {}
            
            for i, (key, current_tensor) in enumerate(current_state_dict.items()):
                # Convert parameter to tensor
                new_tensor = torch.tensor(parameters[i], dtype=current_tensor.dtype, device=current_tensor.device)
                
                if weight_update_strategy == "direct":
                    # Simple direct update
                    updated_tensor = new_tensor
                
                elif weight_update_strategy == "ema":
                    # Exponential moving average update
                    updated_tensor = (1 - current_mixing_rate) * current_tensor + current_mixing_rate * new_tensor
                
                elif weight_update_strategy == "momentum":
                    # Momentum-based update
                    if key not in previous_weights:
                        # Initialize on first update
                        previous_weights[key] = current_tensor.clone()
                        momentum_update = new_tensor - current_tensor
                    else:
                        # Apply momentum
                        previous_update = previous_weights[key] - current_tensor
                        momentum_update = weight_momentum * previous_update + current_mixing_rate * (new_tensor - current_tensor)
                    
                    updated_tensor = current_tensor + momentum_update
                    # Store current tensor for next round
                    previous_weights[key] = current_tensor.clone()
                
                else:
                    # Fallback to direct update for unknown strategies
                    updated_tensor = new_tensor
                
                # Apply weight constraints if enabled
                if apply_weight_constraints and current_tensor.numel() > 0:
                    # Calculate weight change ratio
                    weight_change = torch.abs(updated_tensor - current_tensor) / (torch.abs(current_tensor) + 1e-8)
                    
                    # Apply clipping to limit maximum change
                    mask = weight_change > max_weight_change
                    if mask.any():
                        # Apply maximum change in the appropriate direction
                        direction = torch.sign(updated_tensor - current_tensor)
                        max_allowed = current_tensor + direction * max_weight_change * torch.abs(current_tensor)
                        updated_tensor = torch.where(mask, max_allowed, updated_tensor)
                
                new_state_dict[key] = updated_tensor
            
            # Update the model with new parameters
            model.load_state_dict(new_state_dict, strict=True)
            
            # Increment round number
            round_number[0] += 1

        def fit(self, parameters, config):
            """Train the model on the local dataset."""
            local_epochs = config.get("epochs", kwargs.get("epochs", 1))
            if apply_differential_privacy:
                spend_privacy_budget(local_epochs, config)

            self.set_parameters(parameters)
            
            # Training
            model.train()
            
            for _ in range(local_epochs):
                for inputs, targets in train_loader:
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    _check_outputs_for_criterion(outputs, loss_fn)
                    loss = loss_fn(outputs, targets)
                    loss.backward()
                    optimizer.step()

            return self.get_parameters(config={}), len(train_loader.dataset), {}

        def evaluate(self, parameters, config):
            """Evaluate the model on the local test dataset."""
            self.set_parameters(parameters)
            
            if test_loader is None:
                # If no test data, return minimal metrics
                return 0.0, len(train_loader.dataset), {"accuracy": 0.0}
            
            # Evaluation
            model.eval()
            loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for inputs, targets in test_loader:
                    outputs = model(inputs)
                    loss += loss_fn(outputs, targets).item()
                    total += targets.size(0)
                    if isinstance(loss_fn, _float_target_losses()):
                        correct += _count_correct(outputs, targets, loss_fn)
                    else:
                        _, predicted = torch.max(outputs, 1)
                        correct += (predicted == targets).sum().item()

            accuracy = correct / total if total > 0 else 0.0
            avg_loss = loss / len(test_loader) if len(test_loader) > 0 else 0.0
            
            return avg_loss, total, {"accuracy": accuracy}

    # Create and return Flower client
    return PytorchClient().to_client()


def _create_tensorflow_client(
    model: Any,
    data: Union[pd.DataFrame, np.ndarray],
    apply_differential_privacy: bool = False,
    epsilon: float = 1.0,
    delta: float = 1e-5,
    **kwargs: Any,
) -> 'fl.client.Client':
    """
    Create a Flower client for TensorFlow models.
    
    Args:
        model: TensorFlow model
        data: Local training data
        apply_differential_privacy: Whether to apply DP to local training
        epsilon: Privacy budget
        delta: Privacy delta
        **kwargs: Additional parameters
        
    Returns:
        A Flower client instance
    """
    if not _HAS_TENSORFLOW:
        raise ImportError("TensorFlow is required but not installed.")

    try:
        from flwr.client import NumPyClient
    except ImportError:
        raise ImportError("Flower is required but not installed.")

    # Split data into train/test if needed
    train_data = data
    test_data = None
    if "test_data" in kwargs:
        test_data = kwargs["test_data"]
    elif kwargs.get("test_split", 0.0) > 0:
        # Use stratified split for classification tasks
        test_split = kwargs.get("test_split", 0.0)
        
        if isinstance(data, pd.DataFrame):
            # Get target column
            target_col = kwargs.get("target_column")
            
            if target_col is not None and target_col in data.columns:
                y = data[target_col]
                stratify = y if _HAS_SKLEARN else None
                
                if stratify is not None:
                    # Use scikit-learn's stratified split
                    train_data, test_data = train_test_split(
                        data, 
                        test_size=test_split,
                        stratify=stratify,
                        random_state=kwargs.get("random_state", 42)
                    )
                else:
                    # Fallback to simple split if sklearn not available
                    split_idx = int(len(data) * (1 - test_split))
                    train_data = data.iloc[:split_idx]
                    test_data = data.iloc[split_idx:]
            else:
                # Assume last column is target for stratification
                y = data.iloc[:, -1]
                stratify = y if _HAS_SKLEARN else None
                
                if stratify is not None:
                    # Use scikit-learn's stratified split
                    train_data, test_data = train_test_split(
                        data, 
                        test_size=test_split,
                        stratify=stratify,
                        random_state=kwargs.get("random_state", 42)
                    )
                else:
                    # Fallback to simple split if sklearn not available
                    split_idx = int(len(data) * (1 - test_split))
                    train_data = data.iloc[:split_idx]
                    test_data = data.iloc[split_idx:]
        else:  # numpy array
            # Assume last column is target for stratification
            y = data[:, -1]
            stratify = y if _HAS_SKLEARN else None
            
            if stratify is not None:
                # Use scikit-learn's stratified split
                train_data, test_data = train_test_split(
                    data, 
                    test_size=test_split,
                    stratify=stratify,
                    random_state=kwargs.get("random_state", 42)
                )
            else:
                # Fallback to simple split if sklearn not available
                split_idx = int(len(data) * (1 - test_split))
                train_data = data[:split_idx]
                test_data = data[split_idx:]

    # Prepare data
    x_train, y_train = _prepare_data_for_tensorflow(train_data, **kwargs)
    x_test, y_test = (None, None) if test_data is None else _prepare_data_for_tensorflow(test_data, **kwargs)

    # For TensorFlow, we can convert to tf.data.Dataset
    batch_size = kwargs.get("batch_size", 32)
    train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(batch_size)
    
    test_dataset = None
    if x_test is not None and y_test is not None:
        test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(batch_size)

    # Setup for differential privacy if requested
    if apply_differential_privacy:
        try:
            import tensorflow_privacy
            from tensorflow_privacy.privacy.optimizers.dp_optimizer import DPKerasAdamOptimizer
        except ImportError:
            raise ImportError(
                "TensorFlow Privacy is required for differential privacy with TensorFlow. "
                "Please install it with 'pip install tensorflow-privacy'."
            )

        # DP optimizer
        optimizer = DPKerasAdamOptimizer(
            l2_norm_clip=kwargs.get("max_grad_norm", 1.0),
            noise_multiplier=kwargs.get("noise_multiplier", 1.0),
            num_microbatches=kwargs.get("microbatches", 1),
            learning_rate=kwargs.get("learning_rate", 0.001),
        )
    else:
        # Regular optimizer
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=kwargs.get("learning_rate", 0.001)
        )

    # Compile the model
    model.compile(
        optimizer=optimizer,
        loss=kwargs.get("loss", "sparse_categorical_crossentropy"),
        metrics=kwargs.get("metrics", ["accuracy"]),
    )

    # Get weight update configuration from kwargs or use defaults
    weight_update_strategy = kwargs.get("weight_update_strategy", "direct")
    weight_mixing_rate = kwargs.get("weight_mixing_rate", 1.0)
    weight_momentum = kwargs.get("weight_momentum", 0.9)
    apply_weight_constraints = kwargs.get("apply_weight_constraints", False)
    max_weight_change = kwargs.get("max_weight_change", 0.2)
    round_number = [0]  # Use a list to make it mutable in the closure
    previous_weights = {}  # Dictionary to store previous weights for momentum

    # Create the NumPyClient
    class TensorFlowClient(NumPyClient):
        def get_parameters(self, config):
            """Get model parameters as a list of NumPy arrays."""
            return [v.numpy() for v in model.weights]

        def set_parameters(self, parameters):
            """
            Set model parameters with sophisticated update strategies.
            
            Supports different weight update strategies:
            - direct: Directly set new weights
            - ema: Exponential moving average of weights
            - momentum: Use momentum for smoother updates
            
            Also supports:
            - Warm-up periods with increasing mixing rates
            - Weight change constraints to prevent large updates
            """
            # Calculate adaptive mixing rate for warm-up
            current_mixing_rate = weight_mixing_rate
            warmup_rounds = kwargs.get("warmup_rounds", 0)
            if warmup_rounds > 0 and round_number[0] < warmup_rounds:
                # Gradually increase mixing rate during warm-up
                current_mixing_rate = weight_mixing_rate * (round_number[0] + 1) / (warmup_rounds + 1)
            
            # Get current weights for all layers
            current_weights = [w.numpy() for w in model.weights]
            
            # Initialize dictionary mapping layer index to name for tracking
            if not previous_weights and weight_update_strategy == "momentum":
                for i, w in enumerate(model.weights):
                    weight_key = f"layer_{i}"
                    previous_weights[weight_key] = current_weights[i].copy()
            
            # Prepare updated weights
            updated_weights = []
            
            for i, (current_w, new_w) in enumerate(zip(current_weights, parameters)):
                weight_key = f"layer_{i}"
                
                if weight_update_strategy == "direct":
                    # Direct update
                    updated_w = new_w
                
                elif weight_update_strategy == "ema":
                    # Exponential moving average
                    updated_w = (1 - current_mixing_rate) * current_w + current_mixing_rate * new_w
                
                elif weight_update_strategy == "momentum":
                    # Momentum-based update
                    previous_w = previous_weights[weight_key]
                    previous_update = previous_w - current_w
                    momentum_update = weight_momentum * previous_update + current_mixing_rate * (new_w - current_w)
                    updated_w = current_w + momentum_update
                    
                    # Save current weights for next round
                    previous_weights[weight_key] = current_w.copy()
                
                else:
                    # Fallback to direct update
                    updated_w = new_w
                
                # Apply weight constraints if enabled
                if apply_weight_constraints and current_w.size > 0:
                    # Calculate weight change ratio (avoiding division by zero)
                    weight_change = np.abs(updated_w - current_w) / (np.abs(current_w) + 1e-8)
                    
                    # Apply clipping to limit maximum change
                    mask = weight_change > max_weight_change
                    if np.any(mask):
                        # Apply maximum change in the appropriate direction
                        direction = np.sign(updated_w - current_w)
                        max_allowed = current_w + direction * max_weight_change * np.abs(current_w)
                        updated_w = np.where(mask, max_allowed, updated_w)
                
                updated_weights.append(updated_w)
            
            # Apply updated weights to the model
            for i, w in enumerate(model.weights):
                w.assign(updated_weights[i])
            
            # Increment round number
            round_number[0] += 1

        def fit(self, parameters, config):
            """Train the model on the local dataset."""
            self.set_parameters(parameters)
            
            # Training
            local_epochs = config.get("epochs", kwargs.get("epochs", 1))
            history = model.fit(
                train_dataset,
                epochs=local_epochs,
                verbose=kwargs.get("verbose", 0),
            )
            
            # Return updated weights, sample size, and metrics
            return self.get_parameters(config={}), len(x_train), {
                "loss": history.history.get("loss", [0])[-1]
            }

        def evaluate(self, parameters, config):
            """Evaluate the model on the local test dataset."""
            self.set_parameters(parameters)
            
            if test_dataset is None:
                # If no test data, return minimal metrics
                return 0.0, len(x_train), {"accuracy": 0.0}
            
            # Evaluation
            loss, accuracy = model.evaluate(test_dataset, verbose=kwargs.get("verbose", 0))
            
            return loss, len(x_test), {"accuracy": accuracy}

    # Create and return Flower client
    return TensorFlowClient().to_client()


def _create_pytorch_client_fn(
    model: Any,
    client_datasets: Dict[str, Union[pd.DataFrame, np.ndarray]],
    config: FederatedConfig,
    **kwargs: Any,
) -> Callable[[str], 'fl.client.Client']:
    """
    Create a function that returns PyTorch clients for simulation.
    
    Args:
        model: The PyTorch model architecture (will be copied for each client)
        client_datasets: Dictionary mapping client IDs to their datasets
        config: Federated learning configuration
        **kwargs: Additional parameters
        
    Returns:
        A function that creates clients based on client ID
    """
    import copy

    def client_fn(cid: str) -> 'fl.client.Client':
        # Create a copy of the model for this client
        client_model = copy.deepcopy(model)
        
        # Get this client's dataset
        data = _get_client_dataset(client_datasets, cid)
        
        # Pass weight update configuration to client
        client_kwargs = {
            **kwargs,
            "weight_update_strategy": config.weight_update_strategy,
            "weight_mixing_rate": config.weight_mixing_rate,
            "weight_momentum": config.weight_momentum,
            "warmup_rounds": config.warmup_rounds,
            "apply_weight_constraints": config.apply_weight_constraints,
            "max_weight_change": config.max_weight_change,
        }
        
        # Create the client
        return _create_pytorch_client(
            model=client_model,
            data=data,
            apply_differential_privacy=config.apply_differential_privacy,
            epsilon=config.epsilon,
            delta=config.delta,
            **client_kwargs
        )
    
    return client_fn


def _create_tensorflow_client_fn(
    model: Any,
    client_datasets: Dict[str, Union[pd.DataFrame, np.ndarray]],
    config: FederatedConfig,
    **kwargs: Any,
) -> Callable[[str], 'fl.client.Client']:
    """
    Create a function that returns TensorFlow clients for simulation.
    
    Args:
        model: The TensorFlow model architecture (will be copied for each client)
        client_datasets: Dictionary mapping client IDs to their datasets
        config: Federated learning configuration
        **kwargs: Additional parameters
        
    Returns:
        A function that creates clients based on client ID
    """
    import copy

    def client_fn(cid: str) -> 'fl.client.Client':
        # Create a copy of the model for this client
        client_model = tf.keras.models.clone_model(model)
        client_model.set_weights(model.get_weights())
        
        # Get this client's dataset
        data = _get_client_dataset(client_datasets, cid)
        
        # Pass weight update configuration to client
        client_kwargs = {
            **kwargs,
            "weight_update_strategy": config.weight_update_strategy,
            "weight_mixing_rate": config.weight_mixing_rate,
            "weight_momentum": config.weight_momentum,
            "warmup_rounds": config.warmup_rounds,
            "apply_weight_constraints": config.apply_weight_constraints,
            "max_weight_change": config.max_weight_change,
        }
        
        # Create the client
        return _create_tensorflow_client(
            model=client_model,
            data=data,
            apply_differential_privacy=config.apply_differential_privacy,
            epsilon=config.epsilon,
            delta=config.delta,
            **client_kwargs
        )
    
    return client_fn


def _get_strategy_kwargs(config: FederatedConfig, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Get the additional arguments for the Flower strategy.

    They make the server announce the number of rounds to the clients, which need it
    to spread their privacy budget over the whole training.
    """
    strategy_kwargs = dict(kwargs.get("strategy_kwargs", {}))
    custom_config_fn = strategy_kwargs.get("on_fit_config_fn")

    def fit_config(server_round: int) -> Dict[str, Any]:
        custom_config = custom_config_fn(server_round) if custom_config_fn else {}
        return {"num_rounds": config.num_rounds, **custom_config}

    strategy_kwargs["on_fit_config_fn"] = fit_config
    return strategy_kwargs


def _create_pytorch_server(
    model: Any,
    config: FederatedConfig,
    **kwargs: Any,
) -> 'fl.server.Server':
    """
    Create a Flower server for coordinating federated learning with PyTorch models.
    
    Args:
        model: Initial PyTorch model
        config: Federated learning configuration
        **kwargs: Additional parameters
        
    Returns:
        A configured Flower server
    """

    if not _HAS_FLOWER:  # Add missing Flower check
        raise ImportError("Flower is required but not installed.")

    # Make sure PyTorch is available
    if not _HAS_PYTORCH:
        raise ImportError("PyTorch is required but not installed.")
    
    # Define model weights as strategy parameters conversion function
    def get_weights(model):
        return [val.cpu().numpy() for _, val in model.state_dict().items()]
        
    def set_weights(model, weights):
        params_dict = zip(model.state_dict().keys(), weights)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)
        return model
    
    # Define strategy for server
    from flwr.server.strategy import FedAvg
    
    # Create strategy with appropriate config
    # Note: SecureAgg is now implemented using SecAggWorkflow/SecAggPlusWorkflow in newer Flower versions
    # so we just use regular FedAvg here
    strategy = FedAvg(
        initial_parameters=fl.common.ndarrays_to_parameters(get_weights(model)),
        fraction_fit=config.fraction_fit,
        min_fit_clients=config.min_fit_clients,
        min_available_clients=config.min_available_clients,
        evaluate_fn=kwargs.get("evaluate_fn", None),  # Changed from eval_fn
        **_get_strategy_kwargs(config, kwargs)
    )
    
    # Create and return server
    from flwr.server.client_manager import SimpleClientManager
    return fl.server.Server(strategy=strategy, client_manager=SimpleClientManager())


def _create_tensorflow_server(
    model: Any,
    config: FederatedConfig,
    **kwargs: Any,
) -> 'fl.server.Server':
    """
    Create a Flower server for coordinating federated learning with TensorFlow models.
    
    Args:
        model: Initial TensorFlow model
        config: Federated learning configuration
        **kwargs: Additional parameters
        
    Returns:
        A configured Flower server
    """
    # Make sure TensorFlow is available
    if not _HAS_TENSORFLOW:
        raise ImportError("TensorFlow is required but not installed.")
    
    # Define model weights as strategy parameters conversion function
    def get_weights(model):
        return [w.numpy() for w in model.weights]
    
    # Define strategy for server
    from flwr.server.strategy import FedAvg
    
    # Create strategy with appropriate config
    # Note: SecureAgg is now implemented using SecAggWorkflow/SecAggPlusWorkflow in newer Flower versions
    # so we just use regular FedAvg here
    strategy = FedAvg(
        initial_parameters=fl.common.ndarrays_to_parameters(get_weights(model)),
        fraction_fit=config.fraction_fit,
        min_fit_clients=config.min_fit_clients,
        min_available_clients=config.min_available_clients,
        evaluate_fn=kwargs.get("evaluate_fn", None),  # Changed from eval_fn
        **_get_strategy_kwargs(config, kwargs)
    )
    
    # Create and return server
    from flwr.server.client_manager import SimpleClientManager
    return fl.server.Server(strategy=strategy, client_manager=SimpleClientManager())


def _prepare_data_for_pytorch(
    data: Union[pd.DataFrame, np.ndarray], **kwargs: Any
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for use with PyTorch models.
    
    Args:
        data: Input data (DataFrame or numpy array)
        **kwargs: Additional parameters for data preparation
        
    Returns:
        Tuple of (features, labels) as numpy arrays
    """
    # If data is a DataFrame
    if isinstance(data, pd.DataFrame):
        # Check if target column is specified
        target_col = kwargs.get("target_column")
        
        if target_col is not None and target_col in data.columns:
            # Extract features and target
            x = data.drop(columns=[target_col]).values
            y = data[target_col].values
        else:
            # Assume last column is the target
            x = data.iloc[:, :-1].values
            y = data.iloc[:, -1].values
    else:
        # If data is a numpy array, assume last column is the target
        x = data[:, :-1]
        y = data[:, -1]
    
    return x, y


def _prepare_data_for_tensorflow(
    data: Union[pd.DataFrame, np.ndarray], **kwargs: Any
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for use with TensorFlow models.
    
    Args:
        data: Input data (DataFrame or numpy array)
        **kwargs: Additional parameters for data preparation
        
    Returns:
        Tuple of (features, labels) as numpy arrays
    """
    # For TensorFlow, use the same preparation as for PyTorch
    return _prepare_data_for_pytorch(data, **kwargs)


def _save_model(model: Any, path: str, framework: str) -> None:
    """
    Save a trained model to disk.
    
    Args:
        model: The model to save
        path: Path where to save the model
        framework: Framework of the model ('pytorch' or 'tensorflow')
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    
    if framework == "pytorch":
        if not _HAS_PYTORCH:
            warnings.warn("PyTorch is not installed, cannot save model.")
            return
        torch.save(model.state_dict(), path)
    
    elif framework == "tensorflow":
        if not _HAS_TENSORFLOW:
            warnings.warn("TensorFlow is not installed, cannot save model.")
            return
        model.save(path)
    
    else:
        warnings.warn(f"Unknown framework {framework}, model not saved.") 