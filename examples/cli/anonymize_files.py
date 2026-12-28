"""Anonymize CSV, JSON and Parquet files from the command line.

A library wants to give a usage survey to a researcher. Someone exports it from different
systems, so it exists as a CSV, a JSON and a Parquet file. The command

    secureml anonymization k-anonymize INPUT OUTPUT --quasi-id ... --sensitive ... --k ...

reads any of these formats (it looks at the extension of INPUT) and makes the quasi-identifiers
coarser until every combination of them is shared by at least k people. This script runs the
command the way a shell script or scheduled job would, and checks the files it writes.

Run it from any folder:

    python examples/cli/anonymize_files.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

K = 5
QUASI_IDENTIFIERS = ["age", "district"]
SENSITIVE = ["loans"]
READERS = {".csv": pd.read_csv, ".json": pd.read_json, ".parquet": pd.read_parquet}


def make_survey(n=400, seed=3):
    """Invent the members of a library."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "email": [f"member{i:03d}@example.com" for i in range(n)],
            "age": rng.integers(18, 90, n),
            "district": rng.choice(["North", "South", "Harbour", "Island"], n, p=[0.5, 0.3, 0.19, 0.01]),
            "loans": rng.poisson(6, n),
        }
    )


def secureml(*args):
    """Run a secureml command. In a terminal, type `secureml` instead of `python -m secureml.cli`."""
    # -W: Python warns about -m because importing secureml already imports secureml.cli
    command = [sys.executable, "-W", "ignore", "-m", "secureml.cli", *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def smallest_group(table):
    """Count the people per combination of quasi-identifiers and return the smallest count."""
    return int(table.groupby(QUASI_IDENTIFIERS, dropna=False).size().min())


def main():
    survey = make_survey()
    print(f"Original: {len(survey)} people, smallest group: {smallest_group(survey)}")
    assert smallest_group(survey) < K

    # The command copies columns that are neither --quasi-id nor --sensitive without changing or
    # reporting them. An e-mail address identifies a person on its own, so remove it beforehand.
    export = survey.drop(columns="email")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        export.to_csv(folder / "survey.csv", index=False)
        export.to_json(folder / "survey.json", orient="records")
        export.to_parquet(folder / "survey.parquet", index=False)

        # The output can have another format than the input. Always pass --format for JSON and
        # Parquet: the command ignores the extension of the output file and writes CSV by default.
        jobs = [("survey.csv", "csv"), ("survey.json", "parquet"), ("survey.parquet", "json")]
        for number, (source, output_format) in enumerate(jobs, start=1):
            target = folder / f"release_{number}.{output_format}"
            options = [f"--quasi-id={col}" for col in QUASI_IDENTIFIERS]
            options += [f"--sensitive={col}" for col in SENSITIVE]
            options += [f"--k={K}", f"--format={output_format}"]
            print(f"\nsecureml anonymization k-anonymize {source} {target.name} {' '.join(options)}")

            result = secureml("anonymization", "k-anonymize", folder / source, target, *options)
            assert result.returncode == 0, result.stderr

            release = READERS[target.suffix](target)
            suppressed = (release["district"] == "[SUPPRESSED]").sum()
            print(f"  {len(release)} rows, smallest group: {smallest_group(release)}, suppressed: {suppressed}")
            print("  " + release.head(3).to_string(index=False).replace("\n", "\n  "))

            assert smallest_group(release) >= K
            assert list(release.columns) == list(export.columns)
            # Rows can be left out only if fewer than k of them do not fit in any group
            assert len(survey) - K < len(release) <= len(survey)
            if len(release) == len(survey):
                assert release["loans"].tolist() == survey["loans"].tolist()

        # Scripts can rely on the exit code: a misspelled column is an error, and no file is written
        target = folder / "typo.csv"
        result = secureml("anonymization", "k-anonymize", folder / "survey.csv", target, "--quasi-id=agee")
        print(f"\nWith a misspelled column: exit code {result.returncode}, {result.stderr.strip().splitlines()[-1]}")
        assert result.returncode != 0 and not target.exists()

    print(
        "\nAn age in a release is the lower end of a range, not somebody's exact age."
        "\nLimits: the loans are still exact, and a group in which everybody has the same value gives\n"
        "that value away. k-anonymity makes it harder to find a person; it does not make data anonymous."
    )


if __name__ == "__main__":
    main()
