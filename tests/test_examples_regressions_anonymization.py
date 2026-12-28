"""Regression tests for problems that the anonymization examples revealed, on the real code."""

import pandas as pd
import pytest

from conftest import load_unpatched

anonymization = load_unpatched("secureml.anonymization")


@pytest.mark.parametrize("options", [{"strategy": "hash"}, {"strategy": "deterministic", "salt": "test salt"}])
def test_preserve_format_false_keeps_nothing_of_the_original(options):
    data = pd.DataFrame({"contact": ["Ann Example", "Amy Ellis", "ann@example.com", "555-555-0100"]})

    result = anonymization.anonymize(
        data, method="pseudonymization", sensitive_columns=["contact"], preserve_format=False, **options
    )

    # Names used to become initials (the same for both people), and the domain stayed
    assert result["contact"].is_unique
    assert result["contact"].str.fullmatch("[0-9a-f]{32}").all()


def test_fpe_keeps_long_numbers_numeric_and_different():
    """Card numbers, SSNs and phone numbers all became the same row of X's."""
    numbers = [f"4000 0000 0000 {i:04d}" for i in range(100)]
    formats = {
        "card": (numbers, r"\d{4} \d{4} \d{4} \d{4}"),
        "digits": ([number.replace(" ", "") for number in numbers], r"\d{16}"),
        "ssn": ([f"000-00-{i:04d}" for i in range(100)], r"\d{3}-\d{2}-\d{4}"),
        "phone": ([f"+1 (555) 555-{i:04d}" for i in range(100)], r"\+\d \(\d{3}\) \d{3}-\d{4}"),
    }
    data = pd.DataFrame({name: values for name, (values, _) in formats.items()})

    result = anonymization.anonymize(
        data, method="pseudonymization", strategy="fpe", sensitive_columns=list(data), master_key="test key"
    )

    for name, (values, pattern) in formats.items():
        assert result[name].str.fullmatch(pattern).all()
        assert result[name].is_unique
        assert not result[name].isin(values).any()
    # The pseudonym depends on the digits only, not on how they are written
    assert (result["card"].str.replace(" ", "") == result["digits"]).all()


def test_built_in_masks_leave_no_value_unmasked():
    """An SSN without hyphens and an e-mail address without @ stayed readable."""
    data = pd.DataFrame({
        "ssn": ["000-12-3456", "000123456", None],
        "email": ["ann@example.com", "ann.example", None],
    })
    result = anonymization.anonymize(data, method="data-masking", sensitive_columns=["ssn", "email"])
    assert result["ssn"].tolist()[:2] == ["***-12-****", "*********"]
    assert result["email"].tolist()[:2] == ["a***@example.com", "***********"]
    assert result.iloc[2].isna().all()

def _generalize(values, **rule):
    data = pd.DataFrame({"value": values})
    result = anonymization.anonymize(
        data, method="generalization", sensitive_columns=["value"], generalization_rules={"value": rule}
    )
    return result["value"]


def test_generalization_covers_dates_with_a_time_zone():
    """They were returned unchanged, without any message."""
    dates = pd.Series(pd.to_datetime(["2024-03-05 10:15", "2024-03-20 11:00"], utc=True))
    assert _generalize(dates, method="date", level="month").tolist() == ["2024-03", "2024-03"]
    assert _generalize(dates, method="range").tolist() == ["2024-03", "2024-03"]


def test_generalization_with_fractional_steps():
    """1.4 became [1-1) and 1, because the results were cut off to whole numbers."""
    assert _generalize([0.2, 1.4], method="range", range_size=0.5).tolist() == ["[0-0.5)", "[1-1.5)"]
    assert _generalize([0.2, 1.4], method="rounding", base=0.5).tolist() == [0.0, 1.5]
    assert _generalize([12, 38], method="range", range_size=10).tolist() == ["[10-20)", "[30-40)"]


def test_quantile_binning_makes_groups_of_equal_size():
    """The strategy from the docstring was silently treated as equal_width."""
    incomes = [1, 2, 3, 4, 5, 6, 7, 1000]
    for strategy in ["quantile", "equal_frequency"]:
        result = _generalize(incomes, method="binning", num_bins=2, strategy=strategy, labels=["low", "high"])
        assert result.tolist() == ["low"] * 4 + ["high"] * 4


@pytest.mark.parametrize("strategy", ["equal_width", "equal_frequency", "kmeans"])
def test_binning_of_constant_and_empty_columns(strategy):
    """Constant columns crashed or turned missing values into text, and empty ones crashed."""
    constant = _generalize([None, 7.0, 7.0], method="binning", strategy=strategy)
    assert constant.isna().tolist() == [True, False, False]
    assert constant.nunique() == 1
    empty = pd.Series([None, None], dtype=float)
    assert _generalize(empty, method="binning", strategy=strategy).isna().all()
    assert _generalize(empty, method="range").isna().all()


def _k_anonymous(data, **kwargs):
    return anonymization.anonymize(data, k=5, sensitive_columns=["visits"], **kwargs)


def _visitors():
    # Two people without a similar person are removed, which leaves gaps in the row numbers
    return pd.DataFrame({"age": [30, 31] * 20 + [900, 901], "town": ["A", "B"] * 21, "visits": range(42)})


def test_path_objects_are_accepted_like_strings(tmp_path):
    path = tmp_path / "visitors.csv"
    _visitors().to_csv(path, index=False)
    pd.testing.assert_frame_equal(_k_anonymous(path), _k_anonymous(str(path)))


def test_numbers_in_mixed_numpy_arrays_are_treated_as_numbers():
    data = _visitors()
    result = _k_anonymous(data.to_numpy(), columns=list(data.columns))
    assert result.tolist() == _k_anonymous(data).to_numpy().tolist()


def test_arrow_result_has_no_additional_index_column():
    pa = pytest.importorskip("pyarrow")
    data = _visitors()
    expected = _k_anonymous(data)
    assert len(expected) < len(data)
    result = _k_anonymous(pa.Table.from_pandas(data))
    assert result.column_names == list(data.columns)
    assert result.num_rows == len(expected)
