"""All synthetic data methods of SecureML on one table of invented loan applicants.

1. simple        column by column, links between columns are lost
2. statistical   keeps the correlations between numbers
3. detection     let the library find the sensitive columns
4. schema        no data at all, only column names and types
5. sdv-copula, sdv-ctgan   models of the Synthetic Data Vault (SDV)
6. gan           older name, runs sdv-ctgan if SDV is installed
7. copula        with the options of SecureML's own implementation
8. comparison    of the fast methods

Synthetic data is not automatically anonymous: the models learn from real people, and text columns
that are not marked as sensitive are sampled from the real values. See examples/synthetic/ for a
closer look at each method, including how to measure quality and privacy.

Run it from any folder. With a folder name, two charts are saved there:

    python examples/synthetic_data_examples.py [FOLDER_FOR_CHARTS]

SDV does not support Python 3.15 yet; examples 5 and 6 are skipped there.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from secureml.synthetic import SDV_AVAILABLE, generate_synthetic_data

SENSITIVE = ['name', 'email', 'phone']
NUMERIC = ['age', 'income', 'credit_score', 'loan_amount']
SAMPLES = 300
FIRST_NAMES = ['Ann', 'Bob', 'Carla', 'David', 'Emma', 'Farid']
LAST_NAMES = ['Testson', 'Sampleton', 'Fakeman', 'Demoski', 'Mockford']


def print_header(title):
    """Print a section header with formatting."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def make_applicants(rows=300, seed=42):
    """Invent applicants. Older people earn more, and people who earn more borrow more."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, rows)
    income = (25000 + 900 * age + rng.normal(0, 9000, rows)).round(-2)
    return pd.DataFrame({
        'name': [f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}" for _ in range(rows)],
        'age': age,
        'gender': rng.choice(['Male', 'Female'], rows),
        'email': [f"applicant{i}@example.com" for i in range(rows)],
        'income': income.astype(int),
        'credit_score': rng.normal(720, 40, rows).round().astype(int),
        'loan_amount': (4 * income + rng.normal(0, 30000, rows)).round(-3).astype(int),
        'zipcode': rng.choice(['99901', '99902', '99903', '99904'], rows),
        'phone': [f"555-555-01{i % 100:02d}" for i in range(rows)],
    })


def check(synthetic, data):
    """No value of a sensitive column may come from the original table."""
    assert len(synthetic) == SAMPLES and list(synthetic.columns) == list(data.columns)
    for col in SENSITIVE:
        assert not synthetic[col].isin(data[col]).any(), f"real values in {col}"


def show(synthetic):
    print(synthetic.head(3).to_string(index=False))


def save_charts(folder, data, statistical, gan):
    """Compare distributions, and the position of the rows on the two main components."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, col in zip(axes.flat, NUMERIC):
        bins = np.histogram_bin_edges(pd.concat([data[col], statistical[col]]), 20)
        ax.hist(data[col], bins, alpha=0.5, label='Original')
        ax.hist(statistical[col], bins, alpha=0.5, label='Synthetic')
        ax.set_title(col)
    axes[0, 0].legend()
    figure.savefig(folder / 'statistical_method_comparison.png')

    if gan is not None:
        scaler = StandardScaler().fit(data[NUMERIC])
        pca = PCA(n_components=2).fit(scaler.transform(data[NUMERIC]))
        figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for label, table in (('Original', data), ('GAN (few epochs)', gan)):
            points = pca.transform(scaler.transform(table[NUMERIC]))
            ax.scatter(points[:, 0], points[:, 1], label=label, alpha=0.6)
        ax.set(xlabel='Principal component 1', ylabel='Principal component 2')
        ax.legend()
        figure.savefig(folder / 'gan_pca_comparison.png')
    print(f"\nCharts saved in {folder}")


def example_simple_synthetic(data):
    print_header("Example 1: Simple Synthetic Data Generation")
    print("Original data sample:")
    show(data)
    synthetic = generate_synthetic_data(
        template=data, num_samples=SAMPLES, method="simple", sensitive_columns=SENSITIVE, seed=42
    )
    print("\nSynthetic data sample (names and contact data come from the Faker library):")
    show(synthetic)
    check(synthetic, data)

    print("\nMean and standard deviation, original -> synthetic:")
    for col in NUMERIC:
        print(f"  {col}: {data[col].mean():.0f} -> {synthetic[col].mean():.0f}, "
              f"{data[col].std():.0f} -> {synthetic[col].std():.0f}")
    print("Correlation of income and loan_amount: "
          f"{data['income'].corr(data['loan_amount']):.2f} -> {synthetic['income'].corr(synthetic['loan_amount']):.2f}")
    return synthetic


def example_statistical_synthetic(data):
    print_header("Example 2: Statistical Synthetic Data Generation")
    synthetic = generate_synthetic_data(
        template=data,
        num_samples=SAMPLES,
        method="statistical",
        sensitive_columns=SENSITIVE,
        preserve_dtypes=True,
        # Columns with at most this many different values keep exactly those values
        categorical_threshold=10,
        seed=42,
    )
    show(synthetic)
    check(synthetic, data)

    print("\nOriginal correlation matrix:")
    print(data[NUMERIC].corr().round(2))
    print("\nSynthetic correlation matrix:")
    print(synthetic[NUMERIC].corr().round(2))
    difference = (data[NUMERIC].corr() - synthetic[NUMERIC].corr()).abs().to_numpy().max()
    print(f"\nLargest difference: {difference:.2f}")
    assert difference < 0.2
    return synthetic


def example_auto_sensitive_detection(data):
    print_header("Example 3: Automatic Sensitive Column Detection")
    synthetic = generate_synthetic_data(
        template=data,
        num_samples=SAMPLES,
        method="statistical",
        sensitivity_detection={
            "auto_detect": True,
            "confidence_threshold": 0.5,  # The default
            "sample_size": len(data),  # Look at all rows
        },
        seed=42,
    )
    # The library does not report its choice, but copied text values give it away
    for col in data.columns:
        if not pd.api.types.is_numeric_dtype(data[col]):
            copied = synthetic[col].isin(data[col]).any()
            print(f"  {col}: {'NOT treated as sensitive, contains real values' if copied else 'invented values'}")
    check(synthetic, data)
    print("Income and credit score are not treated as sensitive either. Prefer a list of your own.")


def example_schema_synthetic():
    print_header("Example 4: Schema-Based Synthetic Data Generation")
    schema = {
        "columns": {
            "customer_id": "int",
            "email": "str",
            "age": "int",
            "income": "float",
            "education_level": "category",
            "has_mortgage": "bool",
            "opened": "datetime",
        }
    }
    synthetic = generate_synthetic_data(template=schema, num_samples=20, seed=42)
    show(synthetic)
    print("The values only have the right type: numbers are random between 0 and 100, and nothing is")
    print("related to anything. Good for testing that a program runs, not for training a model.")
    assert synthetic.notna().all().all() and len(synthetic) == 20


def example_sdv_integration(data):
    print_header("Example 5: SDV Integration Methods")
    if not SDV_AVAILABLE:
        print("SDV is not installed, so this example is skipped.")
        return
    options = {
        "template": data,
        "num_samples": SAMPLES,
        "sensitive_columns": SENSITIVE,
        "anonymize_fields": True,  # The default: replace the sensitive columns by Faker values
        # No two applicants may have the same address in the result
        "constraints": [{"type": "unique", "columns": ["email"]}],
        "seed": 42,
    }
    print("sdv-copula:")
    copula = generate_synthetic_data(method="sdv-copula", **options)
    show(copula)
    print("\nsdv-ctgan, with far too few epochs for good results (the default is 300):")
    # batch_size has to be a multiple of 10
    ctgan = generate_synthetic_data(method="sdv-ctgan", epochs=10, batch_size=50, **options)
    show(ctgan)
    print("\nSDV recognizes zipcode by its name and invents new ones, which are not in the original table.")
    for synthetic in (copula, ctgan):
        check(synthetic, data)
        assert synthetic['email'].is_unique


def example_gan_synthetic(data):
    print_header("Example 6: GAN-based Synthetic Data")
    if not SDV_AVAILABLE:
        print("Without SDV this method needs TensorFlow. The example is skipped.")
        return None
    synthetic = generate_synthetic_data(
        template=data,
        num_samples=SAMPLES,
        method="gan",
        sensitive_columns=SENSITIVE,
        epochs=10,  # Far too few for good results
        batch_size=50,
        generator_dim=[64, 64],  # Smaller networks than the default
        discriminator_dim=[64, 64],
        learning_rate=0.001,
        noise_dim=50,
        seed=42,
    )
    show(synthetic)
    check(synthetic, data)
    return synthetic


def example_copula_synthetic(data):
    print_header("Example 7: Copula-based Synthetic Data")
    # These options select SecureML's own implementation. Without them, SDV's is used if installed.
    synthetic = generate_synthetic_data(
        template=data,
        num_samples=SAMPLES,
        method="copula",
        sensitive_columns=SENSITIVE,
        copula_type="gaussian",
        handle_missing="mean",
        categorical_threshold=10,
        seed=42,
    )
    show(synthetic)
    check(synthetic, data)
    print("\nQuartiles (25%, 50%, 75%), original -> synthetic:")
    for col in NUMERIC:
        original, new = (np.quantile(table[col], [0.25, 0.5, 0.75]).round().astype(int) for table in (data, synthetic))
        print(f"  {col}: {original} -> {new}")


def example_methods_comparison(data):
    print_header("Example 8: Comparison of Synthetic Data Generation Methods")
    rows = {}
    for method in ["simple", "statistical", "copula"]:
        synthetic = generate_synthetic_data(
            template=data, num_samples=SAMPLES, method=method, sensitive_columns=SENSITIVE, seed=42
        )
        check(synthetic, data)
        mean, std = data[NUMERIC].mean(), data[NUMERIC].std()
        correlations = (data[NUMERIC].corr() - synthetic[NUMERIC].corr()).abs().to_numpy()
        rows[method] = {
            "means": ((synthetic[NUMERIC].mean() - mean).abs() / std).mean(),
            "deviations": (synthetic[NUMERIC].std() / std - 1).abs().mean(),
            "correlations": correlations[np.triu_indices(len(NUMERIC), 1)].mean(),
        }
    table = pd.DataFrame(rows).T
    print("\nAverage difference from the original data (0 is a perfect match):")
    print(table.round(3).to_string())
    print("\nAll three keep means and deviations. Only the simple method loses the correlations.")
    assert table["means"].max() < 0.25 and table["deviations"].max() < 0.25
    assert table.loc["simple", "correlations"] > 2 * table.loc[["statistical", "copula"], "correlations"].max()


def main():
    warnings.filterwarnings("ignore", message="We strongly recommend saving the metadata")
    data = make_applicants()
    example_simple_synthetic(data)
    statistical = example_statistical_synthetic(data)
    example_auto_sensitive_detection(data)
    example_schema_synthetic()
    example_sdv_integration(data)
    gan = example_gan_synthetic(data)
    example_copula_synthetic(data)
    example_methods_comparison(data)
    if len(sys.argv) > 1:
        save_charts(sys.argv[1], data, statistical, gan)
    print("\nAll synthetic data generation examples completed.")


if __name__ == "__main__":
    main()
