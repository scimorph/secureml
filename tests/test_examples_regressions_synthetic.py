"""Regression tests for bugs found while writing the examples in examples/synthetic."""

import numpy as np
import pandas as pd
import pytest

from conftest import load_unpatched

# Other test modules patch secureml.synthetic for the whole session
synthetic = load_unpatched("secureml.synthetic")

requires_sdv = pytest.mark.skipif(
    not synthetic.SDV_AVAILABLE, reason="SDV is not available for this Python version"
)


@pytest.fixture
def people() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": [f"Testperson Number{i}" for i in range(40)],
            "ssn": [f"000-00-{i:04d}" for i in range(40)],
            "patient_code": [f"CLINIC-{i:05d}" for i in range(40)],
            "diagnosis": ["asthma", "migraine"] * 20,
        }
    )


@pytest.mark.parametrize("column", ["ssn", "patient_code", "diagnosis"])
def test_simple_method_never_copies_sensitive_values(people, column):
    result = synthetic.generate_synthetic_data(
        people, num_samples=100, method="simple", sensitive_columns=[column], seed=1
    )
    assert len(result) == 100
    assert result[column].notna().all()
    assert not result[column].isin(people[column]).any()


@pytest.mark.parametrize("method", ["simple", "statistical"])
def test_seed_makes_fake_values_reproducible(people, method):
    def generate(seed):
        return synthetic.generate_synthetic_data(
            people, num_samples=20, method=method, sensitive_columns=["name"], seed=seed
        )

    pd.testing.assert_frame_equal(generate(3), generate(3))
    assert not generate(3)["name"].equals(generate(4)["name"])


def _statistical(data, **kwargs):
    return synthetic.generate_synthetic_data(
        data, num_samples=1000, method="statistical", sensitive_columns=[], seed=1, **kwargs
    )


def test_statistical_keeps_the_strength_of_correlations():
    """Correlations of 0.6 used to become 1.0."""
    rng = np.random.default_rng(0)
    scores = rng.multivariate_normal([0, 0, 0], [[1, 0.6, -0.4], [0.6, 1, 0], [-0.4, 0, 1]], 1000)
    data = pd.DataFrame(np.exp(scores) * 100, columns=["a", "b", "c"])
    result = _statistical(data)
    difference = data.corr(method="spearman") - result.corr(method="spearman")
    assert difference.abs().to_numpy().max() < 0.12


def test_statistical_accepts_missing_dates_and_keeps_the_date_range():
    """Missing dates used to raise OverflowError, and dates could fall outside the range."""
    dates = pd.Series(pd.date_range("2024-01-01", "2024-12-31"))
    dates[::10] = pd.NaT
    result = _statistical(pd.DataFrame({"visit": dates}))
    assert result["visit"].between(dates.min(), dates.max()).all()


def test_statistical_does_not_copy_numbers_with_a_small_spread():
    """Columns with a standard deviation below 1 used to be sampled from the real values."""
    data = pd.DataFrame({"score": np.random.default_rng(0).random(200)})
    result = _statistical(data)
    assert not result["score"].isin(data["score"]).any()
    assert abs(result["score"].mean() - data["score"].mean()) < 0.05


def _copula(data, **kwargs):
    return synthetic.generate_synthetic_data(
        data, num_samples=1000, method="copula", sensitive_columns=[], seed=1, **kwargs
    )


@pytest.mark.parametrize("options", [{}, {"copula_type": "gaussian", "handle_missing": "median"}])
def test_copula_accepts_its_options_and_keeps_the_table(options):
    """The options used to raise TypeError when SDV was installed."""
    rng = np.random.default_rng(0)
    age = rng.integers(20, 80, 500).astype(float)
    data = pd.DataFrame(
        {
            "region": rng.choice(["north", "south", "west"], 500, p=[0.7, 0.25, 0.05]),
            "age": age,
            "premium": age * 10 + rng.normal(0, 60, 500),
        }
    )
    result = _copula(data, **options)
    assert list(result.columns) == list(data.columns)
    assert result["age"].corr(result["premium"]) > 0.8
    shares = result["region"].value_counts(normalize=True)
    assert shares["north"] == pytest.approx(0.7, abs=0.08)


def test_copula_options_cannot_be_mixed_with_sdv_options(monkeypatch):
    monkeypatch.setattr(synthetic, "SDV_AVAILABLE", True)
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(TypeError, match="cannot be combined"):
        _copula(data, copula_type="gaussian", enforce_rounding=True)


def test_own_copula_keeps_categories_and_accepts_constants_and_missing_dates(monkeypatch):
    """All categories used to become equally frequent, and a constant column crashed."""
    monkeypatch.setattr(synthetic, "SDV_AVAILABLE", False)
    dates = pd.Series(pd.date_range("2024-01-01", periods=200))
    dates[::10] = pd.NaT
    data = pd.DataFrame(
        {"plan": ["basic"] * 180 + ["gold"] * 20, "year": 2024, "start": dates}
    )
    result = _copula(data)
    assert list(result.columns) == ["plan", "year", "start"]
    assert (result["plan"] == "basic").mean() == pytest.approx(0.9, abs=0.05)
    assert (result["year"] == 2024).all()
    assert result["start"].between(dates.min(), dates.max()).all()


def test_unknown_sensitive_column_is_an_error(people):
    """A typo was ignored, and the real values of the column stayed in the output."""
    with pytest.raises(ValueError, match="patient_kode"):
        synthetic.generate_synthetic_data(people, sensitive_columns=["patient_kode"])


def _shifts():
    rng = np.random.default_rng(0)
    city = rng.choice(["NY", "LA", "SF"], 120)
    start = rng.integers(0, 20, 120)
    return pd.DataFrame({
        "city": city,
        "state": np.where(city == "NY", "New York", "California"),
        "start": start,
        "end": start + rng.integers(1, 5, 120),
    })


@requires_sdv
def test_unique_constraint_holds_together_with_other_constraints():
    # 60 combinations of city and start, so many rows are rejected and sampled again
    result = synthetic.generate_synthetic_data(
        _shifts(), num_samples=45, method="sdv-copula", sensitive_columns=[], seed=0,
        constraints=[
            {"type": "fixed_combinations", "column_names": ["city", "state"]},
            {"type": "inequality", "low_column": "start", "high_column": "end"},
            {"type": "unique", "columns": ["city", "start"]},
        ],
    )
    assert len(result) == 45
    assert not result.duplicated(["city", "start"]).any()
    assert (result["start"] <= result["end"]).all()


@requires_sdv
def test_impossible_unique_constraint_gives_fewer_rows_and_a_warning():
    with pytest.warns(UserWarning, match="Only 2 of 10"):
        result = synthetic.generate_synthetic_data(
            # SDV would invent new values for a column called "state"
            _shifts().rename(columns={"state": "team"}), num_samples=10, method="sdv-copula", sensitive_columns=[], seed=0,
            constraints=[{"type": "unique", "columns": ["team"]}],
        )
    assert sorted(result["team"]) == ["California", "New York"]


@requires_sdv
def test_unique_constraint_covers_replaced_sensitive_columns(people):
    result = synthetic.generate_synthetic_data(
        people, num_samples=2000, method="sdv-copula", sensitive_columns=["name"], seed=0,
        constraints=[{"type": "unique", "columns": ["name"]}],
    )
    assert len(result) == 2000
    assert result["name"].is_unique


@requires_sdv
def test_dates_get_no_time_of_day():
    first = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(100) % 40, unit="D")
    stays = pd.DataFrame({
        "check_in": first,
        "check_out": first + pd.to_timedelta(np.arange(100) % 7 + 1, unit="D"),
    })
    result = synthetic.generate_synthetic_data(
        stays, num_samples=50, method="sdv-copula", sensitive_columns=[], seed=0,
        constraints=[
            {"type": "inequality", "low_column": "check_in", "high_column": "check_out"}
        ],
    )
    assert (result["check_out"] == result["check_out"].dt.normalize()).all()
    assert (result["check_in"] <= result["check_out"]).all()


def test_own_copula_does_not_copy_numbers_and_dates():
    """Every number and every date used to be the exact value of a real record."""
    rng = np.random.default_rng(3)
    size = rng.normal(100, 15, 300)
    data = pd.DataFrame(
        {
            "size": size,
            "weight": size * 2 + rng.normal(0, 5, 300),
            "day": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 10**7, 300), unit="s"),
            "rating": rng.choice([1.0, 2.5, 4.0], 300),
        }
    )
    result = synthetic.generate_synthetic_data(
        data, num_samples=1000, method="copula", sensitive_columns=[], seed=1, copula_type="gaussian"
    )
    for column in ["size", "weight", "day"]:
        assert result[column].isin(data[column]).mean() < 0.02
        assert result[column].between(data[column].min(), data[column].max()).all()
    assert result["size"].corr(result["weight"]) == pytest.approx(data["size"].corr(data["weight"]), abs=0.03)
    # Columns with few different values keep them
    assert set(result["rating"]) == {1.0, 2.5, 4.0}


@requires_sdv
@pytest.mark.parametrize("method", ["sdv-ctgan", "sdv-tvae"])
def test_seed_makes_deep_models_reproducible(method):
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"size": rng.normal(size=60), "kind": ["a", "b", "c"] * 20})

    def generate(seed):
        return synthetic.generate_synthetic_data(
            data, num_samples=30, method=method, sensitive_columns=[], seed=seed,
            epochs=1, batch_size=20,
        )

    first = generate(1)
    pd.testing.assert_frame_equal(first, generate(1))
    assert not first.equals(generate(2))


@pytest.fixture
def typed() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "children": pd.array(np.where(rng.random(80) < 0.3, None, rng.integers(0, 5, 80)), dtype="Int64"),
            "consent": pd.array(np.where(rng.random(80) < 0.3, None, rng.random(80) < 0.6), dtype="boolean"),
            "plan": pd.Categorical(
                rng.choice(["basic", "plus", None], 80, p=[0.2, 0.3, 0.5]),
                categories=["basic", "plus", "gold"],
                ordered=True,
            ),
            "joined": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, 80), unit="D"),
        }
    )


@pytest.mark.parametrize(
    "options",
    [{"method": "statistical"}]
    + [{"method": "copula", "handle_missing": how} for how in ("mean", "median", "zero")],
)
def test_nullable_and_ordered_types_and_whole_days_are_kept(typed, options):
    result = synthetic.generate_synthetic_data(typed, 200, sensitive_columns=[], seed=1, **options)
    assert result.dtypes.to_dict() == typed.dtypes.to_dict()
    assert (result["joined"] == result["joined"].dt.normalize()).all()


def test_statistical_keeps_missing_categories(typed):
    result = synthetic.generate_synthetic_data(typed, 200, method="statistical", sensitive_columns=[], seed=1)
    assert result["plan"].isna().mean() == pytest.approx(typed["plan"].isna().mean(), abs=0.02)
    assert not (result["plan"] == "gold").any()


@pytest.mark.parametrize("method", ["simple", "statistical", "copula"])
def test_schema_gives_values_of_the_requested_types(method):
    schema = {
        "columns": {
            "visits": "int", "weight": "float", "smoker": "bool",
            "ward": "category", "admitted": "datetime", "email": "str",
        }
    }
    result = synthetic.generate_synthetic_data(schema, 50, method=method, seed=1)
    assert result.shape == (50, 6) and result.notna().all().all()
    assert [result[col].dtype.kind for col in ["visits", "weight", "smoker", "admitted"]] == list("ifbM")
    assert isinstance(result["ward"].dtype, pd.CategoricalDtype)
    assert result["smoker"].nunique() == 2 and result["email"].str.contains("@").all()
    pd.testing.assert_frame_equal(
        result, synthetic.generate_synthetic_data(schema, 50, method=method, seed=1)
    )


def test_schema_with_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="nonsense"):
        synthetic.generate_synthetic_data({"columns": {"visits": "int"}}, 5, method="nonsense")


@requires_sdv
def test_documented_gan_options_work_with_sdv(people):
    # The defaults of the command line, except for epochs
    result = synthetic.generate_synthetic_data(
        people, 20, method="gan", sensitive_columns=["name", "ssn", "patient_code"], seed=1,
        epochs=1, batch_size=32, learning_rate=0.001, noise_dim=16, preserve_dtypes=True,
    )
    assert len(result) == 20


@requires_sdv
def test_impossible_ctgan_batch_size_is_explained(people):
    with pytest.raises(ValueError, match="batch_size"):
        synthetic.generate_synthetic_data(
            people, 20, method="sdv-ctgan", sensitive_columns=["name"], epochs=1, batch_size=32
        )
