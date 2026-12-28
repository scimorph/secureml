"""Anonymize the same table in every input format that anonymize() accepts.

Data comes as DataFrames, API records, arrays or files. anonymize() takes all of them and
returns the same format again. Files are the exception: they give a pandas DataFrame, and the
file itself is not changed. The script checks that every format leads to the same result.

Run from any folder:  python examples/anonymization/input_formats.py
"""

import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from secureml import anonymize

K = 5
COLUMNS = ["age", "district", "visits"]


def make_visitors(rows=300, seed=6):
    """Invented library visitors. Names and card numbers were left out before this step."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.integers(18, 80, rows),
        "district": rng.choice(["north", "south", "harbor"], rows, p=[0.55, 0.4, 0.05]),
        "visits": rng.poisson(9, rows),  # what the analysis is about
    })


def to_rows(result):
    """Bring any result into one comparable form: a list of tuples."""
    if isinstance(result, (pl.DataFrame, pa.Table)):
        result = result.to_dict(as_series=False) if isinstance(result, pl.DataFrame) else result.to_pydict()
    if isinstance(result, (list, np.ndarray)) and not isinstance(result[0], dict):
        result = pd.DataFrame(result, columns=COLUMNS)
    result = pd.DataFrame(result)
    assert list(result.columns) == COLUMNS, f"unexpected columns: {list(result.columns)}"
    return [(str(age), str(district), int(visits)) for age, district, visits in result.to_numpy()]


def main():
    visitors = make_visitors()

    with tempfile.TemporaryDirectory() as folder:
        csv_path = Path(folder) / "visitors.csv"
        json_path = Path(folder) / "visitors.json"
        visitors.to_csv(csv_path, index=False)
        visitors.to_json(json_path, orient="records")  # [{"age": 41, ...}, ...]

        rows = [tuple(row) for row in visitors.itertuples(index=False)]
        inputs = {
            "pandas DataFrame": visitors,
            "list of records": visitors.to_dict("records"),
            "dict of lists": visitors.to_dict("list"),
            "NumPy array": visitors.to_numpy(),  # has no column names
            "list of rows": rows,  # has no column names either
            "CSV path": csv_path,
            "JSON path": str(json_path),
            "Polars DataFrame": pl.from_pandas(visitors),
            "Arrow table": pa.Table.from_pandas(visitors),
        }

        results = {}
        for name, data in inputs.items():
            needs_names = name in ("NumPy array", "list of rows")
            results[name] = anonymize(
                data,
                method="k-anonymity",
                k=K,
                sensitive_columns=["visits"],  # kept as it is; the others are generalized
                columns=COLUMNS if needs_names else None,
            )

        assert len(pd.read_csv(csv_path)) == len(visitors), "the file must not change"

    print(f"{'input':<18}{'result':<12}first row")
    expected = to_rows(results["pandas DataFrame"])
    for name, result in results.items():
        anonymized = to_rows(result)
        print(f"{name:<18}{type(result).__name__:<12}{anonymized[0]}")
        assert anonymized == expected, f"{name} gives another result"
        wanted = pd.DataFrame if "path" in name else type(inputs[name])
        assert type(result) is wanted

    groups = Counter(row[:2] for row in expected)
    print(f"\nAll {len(results)} results are equal. {len(expected)} of {len(visitors)} rows are kept, in "
          f"{len(groups)} groups of at least {min(groups.values())} people (k={K}).")
    assert min(groups.values()) >= K

    print("""
Good to know:
- Files are read with pandas defaults. A postal code such as 01234 becomes the number 1234. Read
  the file yourself, for example pd.read_csv(path, dtype={"postcode": str}), to avoid that.
- k-anonymity hides who a row belongs to, but if everybody in a group has the same value in the
  kept column, that value is still revealed.""")


if __name__ == "__main__":
    main()
