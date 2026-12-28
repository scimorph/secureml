"""Tests of the k-anonymity guarantee on the real code."""

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from hypothesis import given, strategies as st

from conftest import load_unpatched

anonymization = load_unpatched("secureml.anonymization")

START = pd.Timestamp("1950-01-01")
COLUMNS = {
    "number": lambda rng, n: rng.normal(50, 20, n).round(1),
    "integer": lambda rng, n: rng.integers(0, 1000, n),
    "constant": lambda rng, n: np.full(n, 7),
    "missing_number": lambda rng, n: np.where(rng.random(n) < 0.2, np.nan, rng.integers(0, 9, n)),
    "nullable": lambda rng, n: pd.array(np.where(rng.random(n) < 0.2, None, rng.integers(0, 99, n)), dtype="Int64"),
    "flag": lambda rng, n: rng.random(n) < 0.3,
    "text": lambda rng, n: rng.choice(["NY", "LA", "SF", None], n),
    "category": lambda rng, n: pd.Categorical(rng.choice(list("abcdef"), n)),
    "date": lambda rng, n: START + pd.to_timedelta(rng.integers(0, 20000, n), unit="D"),
    "missing_date": lambda rng, n: pd.Series(START + pd.to_timedelta(rng.integers(0, 900, n), unit="D")).where(
        rng.random(n) > 0.2
    ),
    "zoned_date": lambda rng, n: (START + pd.to_timedelta(rng.integers(0, 900, n), unit="D")).tz_localize("UTC"),
    "duration": lambda rng, n: pd.to_timedelta(rng.integers(0, 40, n), unit="D"),
}


def _group_sizes(result, columns):
    # Count in plain Python, independently of the pandas grouping used by the code
    rows = [tuple("missing" if pd.isna(v) else v for v in row) for row in result[columns].astype(object).to_numpy()]
    return {row: rows.count(row) for row in rows}


@given(
    columns=st.lists(st.sampled_from(sorted(COLUMNS)), min_size=1, max_size=4, unique=True),
    seed=st.integers(0, 10_000),
    n=st.integers(1, 120),
    k=st.integers(2, 8),
    strategy=st.sampled_from(["equal_width", "equal_frequency"]),
)
def test_every_group_has_at_least_k_records(columns, seed, n, k, strategy):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({name: COLUMNS[name](rng, n) for name in columns})
    data["diagnosis"] = np.arange(n)
    before = data.copy(deep=True)

    result = anonymization.anonymize(
        data, method="k-anonymity", k=k, sensitive_columns=["diagnosis"], numeric_generalization_strategy=strategy
    )

    pd.testing.assert_frame_equal(data, before)
    sizes = _group_sizes(result, columns)
    assert not sizes or min(sizes.values()) >= k, sizes
    # Sensitive values stay with their record, and at most k - 1 records are removed
    assert result["diagnosis"].tolist() == [before["diagnosis"][i] for i in result.index]
    assert n - len(result) < k


def test_dates_lose_only_as_much_precision_as_needed():
    def anonymized(dates):
        data = pd.DataFrame({"born": dates, "diagnosis": "x"})
        return set(anonymization.anonymize(data, k=5, sensitive_columns=["diagnosis"])["born"])

    def dates(freq):
        return [d + pd.Timedelta(days=i) for d in pd.date_range("1990-01-01", periods=3, freq=freq) for i in range(5)]

    assert anonymized(dates("MS")) == {"1990-01", "1990-02", "1990-03"}
    assert anonymized([pd.Timestamp(y, m, 3) for y in (1990, 1991) for m in range(1, 7)]) == {"1990", "1991"}
    assert anonymized([pd.Timestamp(y, 1, 3) for y in range(1980, 2000)]) == {"1980s", "1990s"}


def test_most_records_survive():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({
        "age": rng.normal(45, 15, 300).round(),
        "city": rng.choice(["NY", "LA", "SF", "CHI"], 300),
        "born": START + pd.to_timedelta(rng.integers(0, 15000, 300), unit="D"),
        "diagnosis": "x",
    })
    result = anonymization.anonymize(data, k=5, sensitive_columns=["diagnosis"])
    assert (result["age"].astype(str) != "[SUPPRESSED]").mean() > 0.8


def test_custom_groups_are_used_and_not_modified():
    groups = {"job": {"nurse": "health", "doctor": "health", "clerk": "office", "cook": "food"}}
    data = pd.DataFrame({"job": ["nurse", "doctor", "clerk", "clerk"] * 5 + ["cook"], "diagnosis": "x"})
    result = anonymization.anonymize(
        data, k=5, sensitive_columns=["diagnosis"], categorical_generalization_levels=groups
    )
    assert set(result["job"]) == {"health", "office"}
    assert groups["job"]["cook"] == "food"


@pytest.mark.parametrize("convert", [pl.from_pandas, pa.Table.from_pandas])
def test_partly_suppressed_numbers_in_polars_and_arrow(convert):
    data = pd.DataFrame({"age": [30] * 20 + [40] * 20 + list(range(50, 58)), "diagnosis": "x"})
    result = anonymization.anonymize(
        convert(data), k=5, sensitive_columns=["diagnosis"], suppression_threshold=0.5
    ).to_pandas()
    assert set(result["age"].astype(str)) == {"30", "40", "[SUPPRESSED]"}
