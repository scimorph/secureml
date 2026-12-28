"""Generate synthetic data from the command line.

A bicycle rental company wants to give developers a table that looks like its customer table.
The command

    secureml synthetic generate INPUT OUTPUT --method ... --samples ... --sensitive ...

learns from INPUT (CSV, JSON or Parquet) and writes invented rows. This script runs it with
its main options: finding sensitive columns automatically, naming them, and the settings of
the statistical, copula and sdv-copula methods. It then compares the results with the real table.

Run it from any folder:

    python examples/cli/generate_synthetic.py

The command also offers the neural network methods sdv-ctgan and gan, which are slow. For gan,
set --epochs, --batch-size, --learning-rate and --noise-dim; sdv-ctgan ignores these options.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

READERS = {".csv": pd.read_csv, ".json": pd.read_json, ".parquet": pd.read_parquet}


def make_customers(n=500, seed=5):
    """Invent customers. Distance and spending are strongly related."""
    rng = np.random.default_rng(seed)
    distance = rng.gamma(2.0, 40.0, n).round(1)
    return pd.DataFrame(
        {
            "full_name": [f"Sample Person{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(n)],
            "email": [f"rider{i:03d}@example.com" for i in range(n)],
            "home_district": rng.choice(["North", "South", "Harbour"], n, p=[0.5, 0.3, 0.2]),
            "joined": pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 90_000_000, n), unit="s"),
            "distance_km": distance,
            "spent_eur": (3 + distance * 0.25 + rng.normal(0, 4, n)).clip(0).round(2),
        }
    )


def secureml(*args):
    """Run a secureml command. In a terminal, type `secureml` instead of `python -m secureml.cli`."""
    # -W: Python warns about -m because importing secureml already imports secureml.cli
    command = [sys.executable, "-W", "ignore", "-m", "secureml.cli", *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def generate(source, target, *options):
    """Run the command, show it, and return what it printed and the table it wrote."""
    print(f"\nsecureml synthetic generate {source.name} {target.name} {' '.join(options)}")
    result = secureml("synthetic", "generate", source, target, *options)
    assert result.returncode == 0, result.stderr
    return result.stdout, READERS[target.suffix](target)


def copied(real, synthetic, column):
    """Fraction of the synthetic values that are the exact value of a real customer."""
    return synthetic[column].astype(str).isin(set(real[column].astype(str))).mean()


def describe(real, synthetic):
    correlation = synthetic["distance_km"].corr(synthetic["spent_eur"], method="spearman")
    print(f"  {len(synthetic)} rows, distance/spending correlation {correlation:.2f}")
    print("  values copied from real customers: " + ", ".join(
        f"{column} {copied(real, synthetic, column):.0%}" for column in ["full_name", "email", "joined"]
    ))
    return correlation


def main():
    customers = make_customers()
    real_correlation = customers["distance_km"].corr(customers["spent_eur"], method="spearman")
    print(f"Real table: {len(customers)} rows, distance/spending correlation {real_correlation:.2f}")

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        customers.to_csv(folder / "customers.csv", index=False)
        customers.to_parquet(folder / "customers.parquet", index=False)

        # 1. Without --sensitive, the command looks for sensitive columns and lists them.
        # A lower --sensitivity-confidence finds more columns, but also more wrong ones.
        output, table = generate(
            folder / "customers.csv", folder / "detected.csv",
            "--method=statistical", "--samples=300",
            "--sensitivity-confidence=0.5", "--sensitivity-sample-size=200",
        )
        detected = [line[2:] for line in output.splitlines() if line.startswith("- ")]
        print(f"  detected as sensitive: {', '.join(detected)}")
        describe(customers, table)
        assert {"full_name", "email"} <= set(detected) and len(table) == 300
        assert copied(customers, table, "email") == copied(customers, table, "full_name") == 0
        # A CSV file has no date type. The dates are text to the command, and text that is
        # not sensitive is picked from the real values.
        assert copied(customers, table, "joined") == 1

        # 2. Parquet keeps the date type, so new dates are generated. Naming the sensitive
        # columns yourself is safer than relying on detection. The output format follows
        # --format, not the extension of the output file.
        named = ["--sensitive=full_name", "--sensitive=email"]
        _, table = generate(
            folder / "customers.parquet", folder / "statistical.parquet",
            "--method=statistical", "--samples=1000", *named, "--categorical-threshold=10", "--format=parquet",
        )
        correlation = describe(customers, table)
        assert len(table) == 1000 and list(table.columns) == list(customers.columns)
        assert copied(customers, table, "email") == 0 and copied(customers, table, "joined") < 0.05
        assert abs(correlation - real_correlation) < 0.15
        shares = table["home_district"].value_counts(normalize=True)
        assert (shares - customers["home_district"].value_counts(normalize=True)).abs().max() < 0.05

        # 3. The copula methods model the relations between columns explicitly
        methods = {
            "copula": ["--copula-type=gaussian", "--fit-method=ml", "--handle-missing=median"],
            "sdv-copula": [],
        }
        for method, options in methods.items():
            _, table = generate(
                folder / "customers.parquet", folder / f"{method}.parquet",
                f"--method={method}", "--samples=1000", *named, *options, "--format=parquet",
            )
            correlation = describe(customers, table)
            assert len(table) == 1000 and copied(customers, table, "email") == 0
            assert copied(customers, table, "joined") < 0.05
            assert abs(correlation - real_correlation) < 0.2

        # 4. A misspelled column name is an error. Otherwise the real e-mails would stay in.
        target = folder / "typo.csv"
        result = secureml("synthetic", "generate", folder / "customers.csv", target, "--sensitive=e-mail")
        print(f"\nWith a misspelled column: exit code {result.returncode}")
        print("  " + result.stderr.strip().splitlines()[-1].replace(str(folder), "..."))
        assert result.returncode != 0 and not target.exists()

    print(
        "\nThe command has no option for a random seed, so the numbers differ a little in every run."
        "\nSynthetic is not the same as anonymous: rare values and the smallest and largest numbers"
        "\ncan still point to a real customer. Check the output before you share it."
    )


if __name__ == "__main__":
    main()
