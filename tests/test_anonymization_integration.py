"""Tests that run the real anonymization code, which test_anonymization.py replaces with mocks."""

import base64

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from conftest import load_unpatched
from secureml.key_management import KeyManager

anonymization = load_unpatched("secureml.anonymization")

SENSITIVE = ["name", "email", "phone", "account"]
METHODS = [
    ("k-anonymity", {}),
    ("pseudonymization", {}),
    ("pseudonymization", {"strategy": "fpe"}),
    ("pseudonymization", {"strategy": "deterministic", "salt": "salt"}),
    ("pseudonymization", {"strategy": "custom", "mapping": {}}),
    ("data-masking", {}),
    ("generalization", {}),
]
FORMATS = ["dataframe", "records", "dict", "ndarray", "lists", "tuples", "csv", "json", "polars", "arrow"]


@pytest.fixture
def df():
    n = 24
    return pd.DataFrame({
        "name": [f"Ann Lee{chr(97 + i)}" for i in range(n)],
        "email": [f"user{i}@example.com" for i in range(n)],
        "phone": [f"555-123-{i:04d}" for i in range(n)],
        "account": range(10000, 10000 + n),
        "age": range(20, 20 + n),
        "city": ["NY", "LA"] * (n // 2),
    })


def _convert(df, fmt, tmp_path):
    """Return the data in the given format, extra arguments, and the expected result type."""
    columns = {"columns": list(df.columns)}
    if fmt == "dataframe":
        return df, {}, pd.DataFrame
    if fmt == "records":
        return df.to_dict("records"), {}, list
    if fmt == "dict":
        return df.to_dict("list"), {}, dict
    if fmt == "ndarray":
        return df.to_numpy(), columns, np.ndarray
    if fmt == "lists":
        return df.values.tolist(), columns, list
    if fmt == "tuples":
        return [tuple(row) for row in df.values.tolist()], columns, list
    if fmt == "csv":
        df.to_csv(tmp_path / "data.csv", index=False)
        return str(tmp_path / "data.csv"), {}, pd.DataFrame
    if fmt == "json":
        df.to_json(tmp_path / "data.json", orient="records")
        return str(tmp_path / "data.json"), {}, pd.DataFrame
    if fmt == "polars":
        return pl.from_pandas(df), {}, pl.DataFrame
    return pa.Table.from_pandas(df), {}, pa.Table


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(("method", "kwargs"), METHODS)
def test_methods_and_formats(df, fmt, method, kwargs, tmp_path, monkeypatch):
    monkeypatch.setenv("SECUREML_FPE_MASTER_KEY", "ab" * 32)
    data, extra, expected_type = _convert(df, fmt, tmp_path)

    result = anonymization.anonymize(data, method=method, sensitive_columns=SENSITIVE, **extra, **kwargs)

    assert isinstance(result, expected_type)
    if isinstance(result, list):
        assert type(result[0]) is type(data[0])
    if isinstance(result, (pl.DataFrame, pa.Table)):
        result = result.to_pandas()
    elif not isinstance(result, pd.DataFrame):
        result = pd.DataFrame(result, columns=list(df.columns))
    assert result.shape == df.shape
    if method != "k-anonymity":  # k-anonymity keeps sensitive columns and changes the others
        for col in SENSITIVE:
            assert not set(result[col].astype(str)) & set(df[col].astype(str)), col


def test_fpe_with_explicit_key(df):
    def run(key):
        return anonymization.anonymize(
            df, method="pseudonymization", strategy="fpe", sensitive_columns=["account"], master_key=key
        )["account"]

    first = run(b"k" * 32)
    assert first.str.fullmatch(r"\d{5}").all()
    assert first.equals(run("k" * 32))
    assert not first.equals(run(b"z" * 32))


def test_input_is_not_modified(df):
    before = df.copy(deep=True)
    anonymization.anonymize(df, method="pseudonymization", sensitive_columns=SENSITIVE)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("secret", ["ab" * 32, "abc", "not hex", "ab" * 8])
def test_get_encryption_key(secret, monkeypatch):
    monkeypatch.setenv("SECUREML_SOME_KEY", secret)
    manager = KeyManager(use_env_fallback=True)
    key = manager.get_encryption_key("some_key")
    assert len(key) == 32
    assert len(manager.get_encryption_key("some_key", key_bytes=16)) == 16
    assert manager.get_encryption_key("some_key", encoding="hex") == key.hex()
    assert base64.b64decode(manager.get_encryption_key("some_key", encoding="base64")) == key
    if secret == "ab" * 32:
        assert key == bytes.fromhex(secret)
