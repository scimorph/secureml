"""
Privacy-preserving training methods for SecureML.

This module provides tools for training machine learning models
with privacy guarantees like differential privacy.
"""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from secureml.isolated_environments.tf_privacy import run_tf_privacy_function


def differentially_private_train(
    model: Any,
    data: Union[pd.DataFrame, np.ndarray],
    epsilon: float = 1.0,
    delta: float = 1e-5,
    noise_multiplier: Optional[float] = None,
    max_grad_norm: float = 1.0,
    framework: str = "auto",
    **kwargs: Any,
) -> Any:
    """
    Train a model using differential privacy.

    This function wraps various differential privacy implementations to provide
    privacy-preserving training for machine learning models.

    Args:
        model: The model architecture to train (compatible with the chosen framework)
        data: The training data (DataFrame or numpy array)
        epsilon: The privacy budget (smaller values provide stronger privacy guarantees)
        delta: The privacy delta parameter (smaller values provide stronger privacy)
        noise_multiplier: Manually set the noise multiplier instead of epsilon/delta
        max_grad_norm: Maximum norm of gradients for clipping
        framework: ML framework to use ('pytorch', 'tensorflow', or 'auto' to detect)
        **kwargs: Additional parameters passed to the underlying training function

    Returns:
        The trained model

    Raises:
        ValueError: If the framework is not supported or cannot be detected
        ImportError: If the required dependencies are not installed
    """
    if epsilon <= 0:
        raise ValueError("Epsilon must be a positive number.")
    
    # Determine which framework to use
    if framework == "auto":
        framework = _detect_framework(model)

    # Apply differential privacy based on the framework
    if framework == "pytorch":
        return _train_with_opacus(
            model, data, epsilon, delta, noise_multiplier, max_grad_norm, **kwargs
        )
    elif framework == "tensorflow":
        return _train_with_tf_privacy(
            model, data, epsilon, delta, noise_multiplier, max_grad_norm, **kwargs
        )
    else:
        raise ValueError(
            f"Unsupported framework: {framework}. "
            f"Supported frameworks are 'pytorch' and 'tensorflow'."
        )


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
    try:
        import torch
        if isinstance(model, torch.nn.Module):
            return "pytorch"
    except ImportError:
        pass

    # Check for TensorFlow
    try:
        import tensorflow as tf
        if isinstance(model, tf.keras.Model) or isinstance(model, tf.Module):
            return "tensorflow"
    except ImportError:
        pass

    # If we got here, we couldn't detect the framework
    raise ValueError(
        "Could not detect the model framework. "
        "Please specify the framework manually."
    )


def _train_with_opacus(
    model: Any,
    data: Union[pd.DataFrame, np.ndarray],
    epsilon: float,
    delta: float,
    noise_multiplier: Optional[float],
    max_grad_norm: float,
    **kwargs: Any,
) -> Any:
    """
    Train a PyTorch model with differential privacy using Opacus.

    Args:
        model: PyTorch model to train
        data: Training data
        epsilon: Privacy budget
        delta: Privacy delta
        noise_multiplier: Noise multiplier for privacy
        max_grad_norm: Maximum gradient norm for clipping
        **kwargs: Additional training parameters

    Returns:
        The trained model

    Raises:
        ImportError: If Opacus or PyTorch is not installed
    """
    try:
        import torch
        from opacus import PrivacyEngine
    except ImportError:
        raise ImportError(
            "Opacus or PyTorch is not installed. "
            "Please install it with 'pip install opacus torch'."
        )

    # Extract training parameters from kwargs
    batch_size = kwargs.get("batch_size", 64)
    epochs = kwargs.get("epochs", 10)
    learning_rate = kwargs.get("learning_rate", 0.001)
    validation_split = kwargs.get("validation_split", 0.2)
    shuffle = kwargs.get("shuffle", True)
    verbose = kwargs.get("verbose", True)
    criterion = kwargs.get("criterion", torch.nn.CrossEntropyLoss())
    device = kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    # Move model to the appropriate device
    model = model.to(device)

    # Convert data to PyTorch format if needed
    x_data, y_data = _prepare_data_for_torch(data, **kwargs)
    
    # Create validation split if requested
    if validation_split > 0 and len(x_data) > 1:
        val_size = int(len(x_data) * validation_split)
        indices = torch.randperm(len(x_data))
        train_indices = indices[val_size:]
        val_indices = indices[:val_size]
        
        # Ensure x_train and x_val are 2D
        x_train = np.atleast_2d(x_data[train_indices])
        y_train = y_data[train_indices]
        
        x_val = np.atleast_2d(x_data[val_indices])
        y_val = y_data[val_indices]
    else:
        x_train, y_train = x_data, y_data
        x_val, y_val = None, None

    # Create a DataLoader for training
    train_dataset = torch.utils.data.TensorDataset(
        *_to_torch_tensors(x_train, y_train, criterion)
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=shuffle
    )
    
    # Create validation DataLoader if validation data exists
    val_loader = None
    if x_val is not None and y_val is not None:
        val_dataset = torch.utils.data.TensorDataset(
            *_to_torch_tensors(x_val, y_val, criterion)
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )

    # Validate the model for DP training
    model = _make_dp_compatible(model)

    # Setup optimizer
    optimizer_class = kwargs.get("optimizer", torch.optim.Adam)
    optimizer = optimizer_class(
        model.parameters(), 
        lr=learning_rate,
        **kwargs.get("optimizer_kwargs", {})
    )

    # Setup PrivacyEngine
    privacy_engine = PrivacyEngine()
    
    # Make the model private with either epsilon/delta or noise_multiplier
    if noise_multiplier is not None:
        model, optimizer, train_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
        )
    else:
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            epochs=epochs,
            target_epsilon=epsilon,
            target_delta=delta,
            max_grad_norm=max_grad_norm,
        )

    # Training loop
    best_val_loss = float('inf')
    early_stopping_patience = kwargs.get("early_stopping_patience", 0)
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, targets in train_loader:
            # Move tensors to the appropriate device
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(inputs)
            _check_outputs_for_criterion(outputs, criterion)
            
            # Calculate loss
            loss = criterion(outputs, targets)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Update metrics. Poisson sampling can give an empty batch, whose loss is NaN
            if inputs.size(0) > 0:
                train_loss += loss.item() * inputs.size(0)
                train_total += targets.size(0)
                train_correct += _count_correct(outputs.detach(), targets, criterion)
        
        # Calculate average training metrics
        train_loss = train_loss / max(train_total, 1)
        train_accuracy = train_correct / max(train_total, 1)
        
        # Validation phase if validation data exists
        val_loss = 0.0
        val_accuracy = 0.0
        
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for inputs, targets in val_loader:
                    # Move tensors to the appropriate device
                    inputs, targets = inputs.to(device), targets.to(device)
                    
                    # Forward pass
                    outputs = model(inputs)
                    
                    # Calculate loss
                    loss = criterion(outputs, targets)
                    
                    # Update metrics
                    val_loss += loss.item() * inputs.size(0)
                    val_total += targets.size(0)
                    val_correct += _count_correct(outputs, targets, criterion)
            
            # Calculate average validation metrics
            val_loss = val_loss / val_total
            val_accuracy = val_correct / val_total
            
            # Check for early stopping
            if early_stopping_patience > 0:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save the best model state
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch+1}")
                        # Load the best model state
                        if best_model_state is not None:
                            model.load_state_dict(best_model_state)
                        break
        
        # Print epoch results
        if verbose:
            message = f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f}"
            if _is_classification(criterion):
                message += f" - Accuracy: {train_accuracy:.4f}"
            if val_loader is not None:
                message += f" - Val Loss: {val_loss:.4f}"
                if _is_classification(criterion):
                    message += f" - Val Accuracy: {val_accuracy:.4f}"
            print(message)
    
    # Get the privacy budget spent
    if hasattr(privacy_engine, "get_epsilon"):
        spent_epsilon = privacy_engine.get_epsilon(delta)
        if verbose:
            print(f"Privacy budget spent (epsilon = {spent_epsilon:.4f}, delta = {delta})")
    
    return model


def _make_dp_compatible(model: Any) -> Any:
    """
    Replace layers that differential privacy does not allow, such as BatchNorm.

    BatchNorm mixes the rows of a batch, so Opacus replaces it with GroupNorm. For small
    BatchNorm1d layers it uses one group per feature. With table data each group then holds
    a single number, which is always normalized to 0, and the model cannot learn. A single
    group for all features works for table data as well as for sequences.

    Returns:
        The model itself if it needs no change, otherwise a changed copy
    """
    import torch
    from opacus.validators import ModuleValidator

    if ModuleValidator.is_valid(model):
        return model

    fixed_model = ModuleValidator.fix(model)
    for name, module in model.named_modules():
        if type(module) is not torch.nn.BatchNorm1d:
            continue
        replacement = fixed_model.get_submodule(name)
        if not isinstance(replacement, torch.nn.GroupNorm):
            continue  # Frozen layers are left alone
        single_group = torch.nn.GroupNorm(1, module.num_features, affine=module.affine)
        if module.affine:
            single_group.to(replacement.weight.device)
        if name == "":
            return single_group
        parent_name, _, child_name = name.rpartition(".")
        setattr(fixed_model.get_submodule(parent_name), child_name, single_group)
    return fixed_model


def _uses_class_indices(criterion: Any) -> bool:
    """Tell whether a loss expects one integer class index per row as its target."""
    import torch

    return isinstance(criterion, (torch.nn.CrossEntropyLoss, torch.nn.NLLLoss))


def _is_classification(criterion: Any) -> bool:
    """Tell whether accuracy makes sense for a loss."""
    import torch

    return _uses_class_indices(criterion) or isinstance(
        criterion, (torch.nn.BCELoss, torch.nn.BCEWithLogitsLoss)
    )


def _to_torch_tensors(x: np.ndarray, y: np.ndarray, criterion: Any) -> Tuple[Any, Any]:
    """
    Convert features and labels to tensors in the form that the loss expects.

    Losses over class indices get integer labels of shape (n,). All other losses get
    float targets of shape (n, 1), like the output of a model with one output.
    """
    import torch

    # A DataFrame with both float and boolean columns gives an object array
    features = torch.tensor(np.asarray(x, dtype=np.float32))
    labels = np.asarray(y, dtype=np.float32)
    if _uses_class_indices(criterion):
        if not np.array_equal(labels, np.round(labels)):
            raise ValueError(
                "Class labels must be integers from 0 to the number of classes minus 1, without "
                "missing values. For regression, pass criterion=torch.nn.MSELoss()."
            )
        return features, torch.tensor(labels).long()
    return features, torch.tensor(labels).reshape(-1, 1)


def _check_outputs_for_criterion(outputs: Any, criterion: Any) -> None:
    """Reject a single output with a loss over classes: it is always 0 and trains nothing."""
    if _uses_class_indices(criterion) and outputs.shape[1] < 2:
        raise ValueError(
            f"{type(criterion).__name__} needs a model with one output per class, but the "
            "model has a single output. For a binary classifier with one output, pass "
            "criterion=torch.nn.BCEWithLogitsLoss(), or torch.nn.BCELoss() if the model "
            "ends with a sigmoid. For regression, pass criterion=torch.nn.MSELoss()."
        )


def _count_correct(outputs: Any, targets: Any, criterion: Any) -> int:
    """Count correct predictions in a batch. Returns 0 if the loss is not a classification loss."""
    import torch

    if not _is_classification(criterion):
        return 0

    if _uses_class_indices(criterion):
        predicted = outputs.argmax(dim=1)
    else:
        # One output: a logit if the loss applies the sigmoid itself, else a probability
        threshold = 0.0 if isinstance(criterion, torch.nn.BCEWithLogitsLoss) else 0.5
        predicted = (outputs > threshold).long()
    return int((predicted.reshape(-1) == targets.reshape(-1)).sum().item())


def _prepare_data_for_torch(data: Union[pd.DataFrame, np.ndarray], **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for PyTorch model training.
    
    Args:
        data: Input data (DataFrame or numpy array)
        **kwargs: Additional parameters for data preparation
        
    Returns:
        Tuple of (features, labels) as numpy arrays
        
    Raises:
        ValueError: If data is empty or has insufficient columns
        KeyError: If specified target_column is not found
        TypeError: If data type is unsupported
    """
    if isinstance(data, pd.DataFrame):
        # Check for empty DataFrame
        if data.shape[0] == 0:
            raise ValueError("DataFrame has no rows")
        
        target_col = kwargs.get("target_column")
        if target_col is not None:
            if target_col not in data.columns:
                raise KeyError(f"Target column '{target_col}' not found in DataFrame")
            x = data.drop(columns=[target_col]).values
            y = data[target_col].values
        else:
            if data.shape[1] < 2:
                raise ValueError("DataFrame must have at least two columns if target_column is not specified")
            x = data.iloc[:, :-1].values
            y = data.iloc[:, -1].values
        
        # Ensure at least one feature column remains
        if x.shape[1] == 0:
            raise ValueError("No features available after extracting target")
    
    elif isinstance(data, np.ndarray):
        # Check array dimensions and shape
        if data.ndim != 2:
            raise ValueError("Numpy array must be 2-dimensional")
        if data.shape[0] == 0:
            raise ValueError("Numpy array has no rows")
        if data.shape[1] < 2:
            raise ValueError("Numpy array must have at least two columns (features and target)")
        
        x = data[:, :-1]
        y = data[:, -1]
    
    else:
        raise TypeError("Data must be a pandas DataFrame or a numpy array")
    
    return x, y


def _train_with_tf_privacy(
    model: Any,
    data: Union[pd.DataFrame, np.ndarray],
    epsilon: float,
    delta: float,
    noise_multiplier: Optional[float],
    max_grad_norm: float,
    **kwargs: Any,
) -> Any:
    """
    Train a TensorFlow model with differential privacy using TensorFlow Privacy in an isolated environment.

    This function uses a separate virtual environment with tensorflow-privacy installed
    to avoid dependency conflicts with the main project.

    Args:
        model: TensorFlow model to train
        data: Training data
        epsilon: Privacy budget
        delta: Privacy delta
        noise_multiplier: Noise multiplier for privacy
        max_grad_norm: Maximum gradient norm for clipping
        **kwargs: Additional training parameters

    Returns:
        The trained model

    Raises:
        RuntimeError: If there's an error when running the function in the isolated environment
        ImportError: If TensorFlow is not installed in the main environment
    """
    try:
        import tensorflow as tf
        import json
        import tempfile
        import os
    except ImportError:
        raise ImportError(
            "TensorFlow is required but not installed. "
            "Please install it with 'pip install tensorflow'."
        )
    
    # Extract training parameters from kwargs to match the PyTorch implementation
    batch_size = kwargs.get("batch_size", 64)
    epochs = kwargs.get("epochs", 10)
    learning_rate = kwargs.get("learning_rate", 0.001)
    validation_split = kwargs.get("validation_split", 0.2)
    shuffle = kwargs.get("shuffle", True)
    verbose = kwargs.get("verbose", True)
    early_stopping_patience = kwargs.get("early_stopping_patience", 0)
    
    # Create a temporary directory for model and data exchange
    with tempfile.TemporaryDirectory() as temp_dir:
        # Save the model architecture and weights
        model_json_path = os.path.join(temp_dir, "model_architecture.json")
        weights_path = os.path.join(temp_dir, "model_weights.weights.h5")
        final_weights_path = os.path.join(temp_dir, "final_weights.weights.h5")
        
        # Serialize model architecture to JSON
        model_json = model.to_json()
        with open(model_json_path, "w") as json_file:
            json_file.write(model_json)
        
        # Save model weights
        model.save_weights(weights_path)
        
        # Prepare data
        if isinstance(data, pd.DataFrame):
            data_path = os.path.join(temp_dir, "data.csv")
            data.to_csv(data_path, index=False)
            data_type = "dataframe"
        else:  # numpy array
            data_path = os.path.join(temp_dir, "data.npy")
            np.save(data_path, data)
            data_type = "numpy"
        
        # Prepare metadata for target column
        target_column = kwargs.get("target_column")
        metadata = {
            "target_column": target_column,
            "data_type": data_type,
            "model_architecture_path": model_json_path,
            "weights_path": weights_path,  # Now "model_weights.weights.h5"
            "final_weights_path": final_weights_path,  # Now "final_weights.weights.h5"
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "validation_split": validation_split,
            "shuffle": shuffle,
            "verbose": verbose,
            "early_stopping_patience": early_stopping_patience,
            "optimizer": kwargs.get("optimizer", "adam"),
            "loss": kwargs.get("loss", "sparse_categorical_crossentropy"),
            "metrics": kwargs.get("metrics", ["accuracy"]),
            "epsilon": epsilon,
            "delta": delta,
            "noise_multiplier": noise_multiplier,
            "max_grad_norm": max_grad_norm
        }
        
        # Save metadata
        metadata_path = os.path.join(temp_dir, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f)
        
        # Run the training function in the isolated environment
        if verbose:
            print("Starting TensorFlow Privacy training in isolated environment...")
        
        result = run_tf_privacy_function(
            "secureml.isolated_environments.tf_privacy_trainer.train_model",
            {
                "metadata_path": metadata_path,
                "data_path": data_path
            }
        )
        
        # Check if training was successful
        if not result.get("success", False):
            error_message = result.get("error", "Unknown error in isolated environment")
            raise RuntimeError(f"TensorFlow Privacy training failed: {error_message}")
        
        # Load the trained weights back into the original model
        if os.path.exists(final_weights_path):
            model.load_weights(final_weights_path)
            
            # Print training metrics if available and verbose mode is on
            if verbose and "metrics" in result:
                metrics = result["metrics"]
                print("\nTraining Results:")
                for key, value in metrics.items():
                    print(f"  {key}: {value}")
                
                # Print privacy budget spent
                if "privacy_spent" in result:
                    privacy = result["privacy_spent"]
                    print(f"Privacy budget spent (epsilon = {privacy['epsilon']:.4f}, delta = {privacy['delta']})")
        else:
            raise RuntimeError("Training completed but model weights file not found")
            
    return model 