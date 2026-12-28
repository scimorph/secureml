"""Text and datetime columns must be treated the same on pandas 2 and pandas 3.

pandas 3 infers a ``str`` dtype instead of ``object`` for text, and microseconds instead of
nanoseconds for datetimes. Missing the first one silently leaves personal data unprotected.
"""

import sys
from unittest.mock import patch

import pandas as pd
import pytest
import spacy

from conftest import load_unpatched


anonymization = load_unpatched("secureml.anonymization")
compliance = load_unpatched("secureml.compliance")
synthetic = load_unpatched("secureml.synthetic")

# None keeps the dtype this pandas version infers
text_dtypes = pytest.mark.parametrize("dtype", [None, object, "string"])


def _text(values, dtype):
    return pd.Series(values, dtype=dtype)


@text_dtypes
def test_sensitive_content_is_detected(dtype):
    data = pd.DataFrame({
        "c1": _text(["bob@corp.com", "amy@corp.com"] * 10, dtype),
        "c2": _text(["John Smith", "Jane Doe"] * 10, dtype),
        "c3": _text(["alpha", "beta"] * 10, dtype),
    })
    assert anonymization._identify_sensitive_columns(data) == ["c1", "c2"]


@text_dtypes
def test_compliance_scans_text_content(dtype):
    data = pd.DataFrame({"c1": _text(["bob@corp.com", "123-45-6789", "MRN 1234567"], dtype)})
    with patch.object(compliance, "get_nlp_model", return_value=spacy.blank("en")):
        personal = compliance.identify_personal_data(data)["content_findings"]
        phi = compliance.identify_phi(data)["content_findings"]
        report = compliance.check_compliance(data, regulation="GDPR")
    assert {"c1: contains possible email", "c1: contains possible ssn"} <= set(personal)
    assert "c1: contains possible mrn" in phi
    assert any("Personal data found in content" in issue["issue"] for issue in report.issues)


@text_dtypes
def test_k_anonymity_covers_text_and_numeric_quasi_identifiers(dtype):
    data = pd.DataFrame({
        "city": _text(["NY"] * 5 + ["LA"] * 4 + ["Rome"], dtype),
        "age": [30] * 5 + [40] * 4 + [77],
        "diagnosis": ["x"] * 10,
    })
    result = anonymization._apply_k_anonymity(data, ["diagnosis"], k=3, suppression_threshold=1.0)
    assert "Rome" not in set(result["city"])
    assert 77 not in set(result["age"])
    assert result.groupby(["city", "age"]).size().min() >= 3


@text_dtypes
def test_statistical_keeps_category_proportions(dtype):
    data = pd.DataFrame({"city": _text(["NY"] * 30 + ["LA"] * 10, dtype)})
    result = synthetic.generate_synthetic_data(data, 100, "statistical", sensitive_columns=[], seed=0)
    assert result["city"].value_counts().to_dict() == {"NY": 75, "LA": 25}


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("method", ["statistical", "copula"])
def test_datetimes_keep_their_range(method, unit, monkeypatch):
    # Without SDV, "copula" uses SecureML's own implementation
    monkeypatch.setattr(synthetic, "SDV_AVAILABLE", False)
    joined = pd.Series(pd.date_range("2020-01-01", "2022-12-31", periods=60)).astype(f"datetime64[{unit}]")
    data = pd.DataFrame({"joined": joined, "city": ["NY", "LA"] * 30})
    result = synthetic.generate_synthetic_data(data, 50, method, sensitive_columns=[], seed=0)
    assert result["joined"].dt.year.between(2018, 2025).all()


@pytest.mark.skipif(sys.version_info < (3, 15), reason="SDV is installable before Python 3.15")
def test_sdv_methods_explain_missing_python_support():
    data = pd.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(ImportError, match=r"SDV does not support Python 3\.15"):
        synthetic.generate_synthetic_data(data, 5, "sdv-copula", sensitive_columns=[])


def test_statistical_keeps_dates_next_to_numbers():
    data = pd.DataFrame({
        "joined": pd.date_range("2020-01-01", periods=40, freq="D"),
        "amount": range(40),
    })
    result = synthetic.generate_synthetic_data(data, num_samples=30, method="statistical", seed=0)
    assert pd.api.types.is_datetime64_any_dtype(result["joined"])
    assert result["joined"].dt.year.between(2019, 2021).all()


def test_lgpd_reports_missing_legal_basis():
    data = pd.DataFrame({"amount": [1, 2, 3]})
    report = compliance.check_compliance(data, regulation="LGPD")
    assert any("legal basis" in issue["issue"] for issue in report.issues)
