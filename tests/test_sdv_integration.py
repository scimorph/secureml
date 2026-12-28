"""Tests that run the real SDV library, which the other synthetic data tests mock."""

import sys

import numpy as np
import pandas as pd
import pytest

from conftest import load_unpatched

synthetic = load_unpatched("secureml.synthetic")


requires_sdv = pytest.mark.skipif(
    sys.version_info >= (3, 15), reason="SDV 2.2.1 requires Python <3.15, so it cannot be installed"
)


@pytest.fixture
def template():
    rng = np.random.default_rng(0)
    city = rng.choice(["NY", "LA", "SF"], 80)
    low = rng.integers(10, 50, 80)
    return pd.DataFrame({
        "code": rng.permutation(1000)[:80],
        "name": [f"Person {i}" for i in range(80)],
        "city": city,
        "state": np.where(city == "NY", "New York", "California"),
        "low": low,
        "high": low + rng.integers(1, 30, 80),
    })


def _generate(template, num_samples=50, **kwargs):
    return synthetic._generate_sdv_synthetic(template, num_samples, ["name"], **kwargs)


@requires_sdv
@pytest.mark.parametrize(
    ("synthesizer_type", "kwargs"),
    [("copula", {}), ("ctgan", {"epochs": 1}), ("tvae", {"epochs": 1})],
)
def test_synthesizers(template, synthesizer_type, kwargs):
    result = _generate(template, synthesizer_type=synthesizer_type, **kwargs)
    assert len(result) == 50
    assert list(result.columns) == list(template.columns)
    assert not set(result["name"]) & set(template["name"])


@requires_sdv
def test_constraints(template):
    result = _generate(
        template,
        num_samples=200,
        constraints=[
            {"type": "unique", "columns": ["code"]},
            {"type": "fixed_combinations", "column_names": ["city", "state"]},
            {"type": "inequality", "low_column": "low", "high_column": "high"},
        ],
    )
    assert len(result) == 200
    assert result["code"].is_unique
    assert set(zip(result["city"], result["state"])) <= set(zip(template["city"], template["state"]))
    assert (result["low"] <= result["high"]).all()


def test_constraint_with_missing_column_is_skipped(template, capsys):
    assert synthetic._create_sdv_constraints([{"type": "unique", "columns": "nope"}], template) == []
    assert "Skipping" in capsys.readouterr().out
