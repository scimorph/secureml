"""
Federated learning examples: PyTorch, TensorFlow, differential privacy, weight update
strategies, and the code for a real server with clients.

Run:  python examples/federated_learning_examples.py
Optional: TensorFlow, for example 2. Without it, that example is skipped.

All clients are simulated on this computer with generated data. Smaller examples about single
topics are in the folder examples/federated.
"""

import logging
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw the chart without a window

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# For PyTorch examples
import torch
import torch.nn as nn

# For TensorFlow examples
try:
    import tensorflow as tf
except ImportError:
    tf = None

# Import SecureML federated learning components
from secureml import federated
from secureml.federated import FederatedConfig, train_federated

# With Ray installed, every simulation would start one worker process per CPU. Simulating the
# clients one after the other in this process gives equivalent results and is much faster here.
federated._HAS_RAY = False


# Create a colorful print header for examples
def print_header(title):
    """Print a section header with formatting."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


# Example 1: Basic Simulation with PyTorch
def example_federated_pytorch():
    """
    Basic federated learning simulation with PyTorch.
    This example demonstrates how to use SecureML's federated learning 
    with a simple PyTorch model on synthetic data.
    """
    print_header("Example 1: Basic Federated Learning with PyTorch")
    
    # Create synthetic dataset
    X, y = make_classification(
        n_samples=1200, 
        n_features=20, 
        n_informative=10, 
        n_classes=2, 
        random_state=42
    )
    # The test data must come from the same call: another random_state is another problem
    X, X_test, y, y_test = train_test_split(X, y, test_size=200, random_state=42)
    
    # Scale features. Real clients would have to agree on the scaling without pooling their data.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Define a simple PyTorch model
    class BinaryClassifier(nn.Module):
        def __init__(self, input_dim):
            super(BinaryClassifier, self).__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
            
        def forward(self, x):
            return self.layers(x)
    
    # Create a model instance
    input_dim = X_scaled.shape[1]
    model = BinaryClassifier(input_dim)
    
    # Simulate 3 clients by splitting the data
    def get_client_data():
        # Split data into 3 parts to simulate 3 clients
        splits = np.array_split(np.arange(len(X_scaled)), 3)
        
        # Create client datasets
        client_data = {}
        for i, indices in enumerate(splits):
            # Combine features and target into one array for each client
            client_X = X_scaled[indices]
            client_y = y[indices].reshape(-1, 1)
            client_data[f"client-{i+1}"] = np.hstack((client_X, client_y))
            
        return client_data
    
    # Configure federated learning
    config = FederatedConfig(
        num_rounds=5,
        fraction_fit=1.0,
        min_fit_clients=2,
        min_available_clients=2
    )
    
    # Train the model using federated learning
    print("Starting federated training with PyTorch model...")
    trained_model = train_federated(
        model=model,
        client_data_fn=get_client_data,
        config=config,
        framework="pytorch",
        batch_size=32,
        learning_rate=0.01,
        epochs=2,  # Local epochs per round
        loss_fn=nn.BCELoss()  # For one output with a sigmoid. The default needs one output per class
    )
    
    print("Federated training completed successfully.")
    
    # Test the trained model
    X_test_scaled = scaler.transform(X_test)
    
    # Evaluate the model
    trained_model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
        outputs = trained_model(X_tensor)
        predicted = (outputs > 0.5).float().numpy().flatten()
        
    accuracy = np.mean(predicted == y_test)
    print(f"Test accuracy: {accuracy:.4f}")
    assert accuracy > 0.8
    
    return trained_model


# Example 2: Federated Learning with TensorFlow
def example_federated_tensorflow():
    """
    Federated learning simulation with TensorFlow.
    This example shows how to use SecureML's federated learning with TensorFlow.
    """
    print_header("Example 2: Federated Learning with TensorFlow")
    
    if tf is None:
        print("Skipped: TensorFlow is not installed.")
        return None
    
    # Create synthetic dataset
    X, y = make_classification(
        n_samples=1200, 
        n_features=20, 
        n_informative=10,
        n_classes=3,  # Multi-class classification
        n_clusters_per_class=2,
        random_state=42
    )
    X, X_test, y, y_test = train_test_split(X, y, test_size=200, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Define a TensorFlow model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(X_scaled.shape[1],)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(3, activation='softmax')  # 3 classes
    ])
    
    # There is no need to compile the model. Every client does that, by default with
    # sparse_categorical_crossentropy, which expects class numbers and not one-hot labels.
    
    # Simulate 4 clients by splitting the data
    def get_client_data():
        # Split data into 4 parts to simulate 4 clients
        splits = np.array_split(np.arange(len(X_scaled)), 4)
        
        # Create client datasets
        client_data = {}
        for i, indices in enumerate(splits):
            # Combine features and class numbers into one array for each client
            client_X = X_scaled[indices]
            client_y = y[indices].reshape(-1, 1)
            client_data[f"client-{i+1}"] = np.hstack((client_X, client_y))
            
        return client_data
    
    # Configure federated learning
    config = FederatedConfig(
        num_rounds=5,
        fraction_fit=0.75,  # Use 75% of clients per round
        min_fit_clients=2,
        min_available_clients=3
    )
    
    # Train the model using federated learning
    print("Starting federated training with TensorFlow model...")
    trained_model = train_federated(
        model=model,
        client_data_fn=get_client_data,
        config=config,
        framework="tensorflow",
        batch_size=32,
        epochs=3  # Local epochs per round
    )
    
    print("Federated training completed successfully.")
    
    # Test the trained model
    probabilities = trained_model.predict(scaler.transform(X_test), verbose=0)
    accuracy = np.mean(probabilities.argmax(axis=1) == y_test)
    print(f"Test accuracy: {accuracy:.4f}")
    
    return trained_model


# Example 3: Federated Learning with Privacy Features
def example_federated_with_privacy():
    """
    Federated learning with differential privacy.
    Every client clips the influence of each record and adds noise while it trains.
    
    Secure aggregation, which hides the update of each client from the server, is NOT available:
    FederatedConfig accepts use_secure_aggregation, but it has no effect at the moment.
    """
    print_header("Example 3: Federated Learning with Privacy Features")
    
    # Create synthetic dataset
    # (more records than above: the noise hides single records, so each client needs many)
    X, y = make_classification(
        n_samples=6000, 
        n_features=10, 
        n_informative=5,
        n_classes=2, 
        random_state=42
    )
    X, X_test, y, y_test = train_test_split(X, y, test_size=1000, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Define a simple PyTorch model
    class BinaryClassifier(nn.Module):
        def __init__(self, input_dim):
            super(BinaryClassifier, self).__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
            
        def forward(self, x):
            return self.layers(x)
    
    # Create a model instance
    input_dim = X_scaled.shape[1]
    model = BinaryClassifier(input_dim)
    
    # Simulate 5 clients by splitting the data
    def get_client_data():
        # Split data into 5 parts to simulate 5 clients
        splits = np.array_split(np.arange(len(X_scaled)), 5)
        
        # Create client datasets
        client_data = {}
        for i, indices in enumerate(splits):
            # Combine features and target into one array for each client
            client_X = X_scaled[indices]
            client_y = y[indices].reshape(-1, 1)
            client_data[f"client-{i+1}"] = np.hstack((client_X, client_y))
            
        return client_data
    
    # Configure federated learning with privacy features
    config = FederatedConfig(
        num_rounds=8,
        fraction_fit=0.8,
        min_fit_clients=3,
        min_available_clients=4,
        apply_differential_privacy=True,  # Enable differential privacy
        epsilon=2.0,  # Privacy budget of each client for all rounds together
        delta=1e-5  # Privacy failure probability, well below 1 / records of a client
    )
    
    # Train the model using federated learning with privacy
    print("Starting privacy-preserving federated training...")
    trained_model = train_federated(
        model=model,
        client_data_fn=get_client_data,
        config=config,
        framework="pytorch",
        batch_size=64,
        learning_rate=0.005,
        epochs=1,  # Use fewer local epochs when applying DP
        loss_fn=nn.BCELoss(),
        max_grad_norm=1.0  # Clipping parameter for differential privacy
    )
    
    print("Privacy-preserving federated training completed successfully.")
    
    # Test the trained model
    X_test_scaled = scaler.transform(X_test)
    
    # Evaluate the model
    trained_model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
        outputs = trained_model(X_tensor)
        predicted = (outputs > 0.5).float().numpy().flatten()
        
    accuracy = np.mean(predicted == y_test)
    print(f"Test accuracy: {accuracy:.4f}")
    assert accuracy > 0.7
    print("Epsilon protects single records against everyone who sees the updates. Scaling the")
    print("features with statistics of all records, as done here for simplicity, is not covered.")
    
    return trained_model


# Example 4: Advanced Weight Update Strategies
def example_federated_weight_strategies():
    """
    Comparing different weight update strategies in federated learning.
    They decide how a client puts the shared weights into its own model before it trains.
    
    In a simulation, clients are created anew in every round, so "its own model" is always the
    untrained one. That is why "ema" and weight constraints hold the training back here, and
    "momentum" does the same as "direct". See examples/federated/weight_update_strategies.py.
    """
    print_header("Example 4: Comparing Weight Update Strategies")
    
    # Create synthetic dataset
    X, y = make_regression(
        n_samples=1200, 
        n_features=20, 
        n_informative=10,
        noise=0.1,
        random_state=42
    )
    X, X_test, y, y_test = train_test_split(X, y, test_size=200, random_state=42)
    
    # Scale features and target
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_scaled = X_scaler.fit_transform(X)
    y_scaled = y_scaler.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Define a simple regression model with PyTorch
    class RegressionModel(nn.Module):
        def __init__(self, input_dim):
            super(RegressionModel, self).__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
            
        def forward(self, x):
            return self.layers(x)
    
    # Simulate non-IID data by creating skewed distributions for clients
    def get_client_data_non_iid():
        """Create non-IID data distribution across clients."""
        # Split samples into 4 clients
        rng = np.random.default_rng(42)
        client_data = {}
        
        # Client 1: mostly lower values of feature 0
        c1_indices = np.where(X_scaled[:, 0] < -0.5)[0][:200]
        client_data["client-1"] = np.hstack((
            X_scaled[c1_indices], 
            y_scaled[c1_indices].reshape(-1, 1)
        ))
        
        # Client 2: mostly higher values of feature 0
        c2_indices = np.where(X_scaled[:, 0] > 0.5)[0][:200]
        client_data["client-2"] = np.hstack((
            X_scaled[c2_indices], 
            y_scaled[c2_indices].reshape(-1, 1)
        ))
        
        # Client 3: mostly mid-range values of feature 0
        c3_indices = np.where((X_scaled[:, 0] >= -0.2) & (X_scaled[:, 0] <= 0.2))[0][:200]
        client_data["client-3"] = np.hstack((
            X_scaled[c3_indices], 
            y_scaled[c3_indices].reshape(-1, 1)
        ))
        
        # Client 4: random mix
        remaining = sorted(set(range(len(X_scaled))) - 
                           set(c1_indices) - 
                           set(c2_indices) - 
                           set(c3_indices))
        c4_indices = rng.choice(remaining, 200, replace=False)
        client_data["client-4"] = np.hstack((
            X_scaled[c4_indices], 
            y_scaled[c4_indices].reshape(-1, 1)
        ))
        
        return client_data
    
    X_test_scaled = X_scaler.transform(X_test)
    y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).flatten()
    
    # Function to train and evaluate model with a specific strategy
    def train_with_strategy(strategy, mixing_rate=0.5, momentum=0.9, constraints=False):
        # Create a new model instance, with the same start and the same batches every time
        torch.manual_seed(42)
        input_dim = X_scaled.shape[1]
        model = RegressionModel(input_dim)
        
        # Configure with the specific strategy
        config = FederatedConfig(
            num_rounds=10,
            fraction_fit=1.0,
            min_fit_clients=3,
            min_available_clients=3,
            weight_update_strategy=strategy,
            weight_mixing_rate=mixing_rate,
            weight_momentum=momentum,
            apply_weight_constraints=constraints,
            max_weight_change=0.2  # Relative change of a weight, only used with constraints
        )
        
        # Train the model
        print(f"Training with {strategy} strategy{' and constraints' if constraints else ''}...")
        trained_model = train_federated(
            model=model,
            client_data_fn=get_client_data_non_iid,
            config=config,
            framework="pytorch",
            batch_size=32,
            learning_rate=0.01,
            epochs=2,
            loss_fn=nn.MSELoss()  # The default loss is for classification
        )
        
        # Evaluate the model
        trained_model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
            predictions = trained_model(X_tensor).numpy().flatten()
            
        # Calculate MSE
        mse = np.mean((predictions - y_test_scaled) ** 2)
        return mse, trained_model
    
    # Compare different strategies
    results = {}
    
    # Direct strategy
    direct_mse, direct_model = train_with_strategy("direct")
    results["direct"] = direct_mse
    
    # EMA strategy
    ema_mse, ema_model = train_with_strategy("ema", mixing_rate=0.3)
    results["ema"] = ema_mse
    
    # Momentum strategy
    momentum_mse, momentum_model = train_with_strategy(
        "momentum", 
        mixing_rate=0.1, 
        momentum=0.9, 
        constraints=False
    )
    results["momentum"] = momentum_mse
    
    # Momentum with constraints
    momentum_constrained_mse, momentum_constrained_model = train_with_strategy(
        "momentum", 
        mixing_rate=0.1, 
        momentum=0.9, 
        constraints=True
    )
    results["momentum_constrained"] = momentum_constrained_mse
    
    # Display results
    print("\nStrategy Comparison Results (MSE of always predicting the mean: "
          f"{np.mean(y_test_scaled ** 2):.5f}):")
    for strategy, mse in results.items():
        print(f"  {strategy}: MSE = {mse:.5f}")
    assert direct_mse < 0.1
    assert abs(momentum_mse - direct_mse) < 0.02, "momentum differs from direct now: update the text"
    assert min(ema_mse, momentum_constrained_mse) > direct_mse, "update the text"
    print("In a simulation, use 'direct': the others give the same result or a worse one.")
    
    # Plot the results
    plt.figure(figsize=(10, 6))
    strategies = list(results.keys())
    mses = [results[s] for s in strategies]
    
    plt.bar(strategies, mses)
    plt.title('Comparison of Weight Update Strategies')
    plt.xlabel('Strategy')
    plt.ylabel('Mean Squared Error (lower is better)')
    plt.ylim(0, max(mses) * 1.2)
    
    # Add values on top of the bars
    for i, mse in enumerate(mses):
        plt.text(i, mse + max(mses) * 0.05, f"{mse:.5f}", ha='center')
    
    # The folder is deleted again. Use a path of your own to keep the chart.
    with tempfile.TemporaryDirectory() as folder:
        chart = Path(folder) / 'federated_strategies_comparison.png'
        plt.savefig(chart)
        plt.close()
        print(f"\nChart of the results: {chart.name}, {chart.stat().st_size // 1024} KB")
    
    return results, direct_model, ema_model, momentum_model, momentum_constrained_model


# Example 5: Client/Server Setup (this is for demonstration - not actually run)
def example_client_server_setup():
    """
    Demonstrate how to set up a federated learning server and client.
    Note: This code is not actually run, but shows the API usage. For a version that runs, see
    examples/federated/grpc_server_and_clients.py.
    """
    print_header("Example 5: Client/Server Setup (Demonstration Only)")
    
    print("Note: This example demonstrates the API but doesn't actually execute.")
    print("In a real deployment, these would be run on separate machines.")
    
    # === Server Setup ===
    print("\n--- Server Side Code ---")
    code = """
    # Import required libraries
    import torch.nn as nn
    from secureml.federated import start_federated_server, FederatedConfig
    
    # Define your model architecture (must match the client's)
    class MedicalDiagnosisModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(20, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 5)  # 5 diagnostic categories
            )
            
        def forward(self, x):
            return self.layers(x)
    
    # Create a model instance
    model = MedicalDiagnosisModel()
    
    # Configure the federated learning
    config = FederatedConfig(
        num_rounds=30,
        fraction_fit=0.8,
        min_fit_clients=5,
        min_available_clients=8,
        server_address="0.0.0.0:8080"  # Listen on all interfaces
        # Privacy is not configured here: every client sets its own budget (see below)
    )
    
    # Start the server
    start_federated_server(
        model=model,
        config=config,
        framework="pytorch"
    )
    """
    print(code)
    
    # === Client Setup ===
    print("\n--- Client Side Code ---")
    code = """
    # Import required libraries
    import torch
    import torch.nn as nn
    import pandas as pd
    from secureml.federated import start_federated_client
    
    # Define the same model architecture as the server
    class MedicalDiagnosisModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(20, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 5)  # 5 diagnostic categories
            )
            
        def forward(self, x):
            return self.layers(x)
    
    # Create a model instance
    model = MedicalDiagnosisModel()
    
    # Load local data
    local_data = pd.read_csv("hospital_data.csv")
    
    # Start the client
    start_federated_client(
        model=model,
        data=local_data,
        server_address="fl-server.example.com:8080",
        framework="pytorch",
        apply_differential_privacy=True,  # The noise is added here, before anything is sent
        epsilon=1.0,  # Budget of this client for all rounds together
        delta=1e-5,
        test_split=0.2,  # Use 20% of data for local evaluation
        batch_size=32,
        learning_rate=0.001,
        optimizer=torch.optim.Adam,  # The class, not a name
        loss_fn=nn.CrossEntropyLoss(),
        target_column="diagnosis"  # Column with the class numbers 0 to 4
    )
    """
    print(code)
    
    print("\nIn a real-world deployment:")
    print("1. The server would run on a dedicated machine/cloud instance")
    print("2. Each client would be a separate organization/device/hospital")
    print("3. Clients connect to the server when they're ready to participate")
    print("4. The training happens without sharing the raw data, but the server sees the update of")
    print("   each client, which can reveal something about its data. Differential privacy limits that.")
    print("5. The connection above is neither encrypted nor authenticated: use a VPN or a TLS proxy")
    
    return None


# Run the examples
if __name__ == "__main__":
    logging.getLogger("flwr").setLevel(logging.ERROR)  # hide the round-by-round log
    torch.manual_seed(42)
    
    print("SecureML Federated Learning Examples")
    print("-----------------------------------")
    
    # Basic PyTorch example
    pytorch_model = example_federated_pytorch()
    
    # TensorFlow example
    tensorflow_model = example_federated_tensorflow()
    
    # Privacy example
    private_model = example_federated_with_privacy()
    
    # Strategy comparison example
    strategy_results = example_federated_weight_strategies()
    
    # Client/server setup example (demonstration only)
    example_client_server_setup()
    
    if tf is None:
        print("\nAll examples completed, except example 2, which needs TensorFlow.")
    else:
        print("\nAll examples completed successfully.")
