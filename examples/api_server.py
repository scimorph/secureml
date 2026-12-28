"""
FastAPI server example demonstrating the SecureML library.

This API provides endpoints for:
1. Anonymizing data
2. Generating synthetic data
3. Checking compliance with privacy regulations

Without arguments, the script starts the server on a free local port, sends a request to
each endpoint and stops the server. With --serve it keeps running, and
http://127.0.0.1:8000/docs shows the interactive documentation.

Run:       python examples/api_server.py
           python examples/api_server.py --serve [--port 8000]
Requires:  pip install fastapi uvicorn

The server has no login, encryption or size limit for requests. Add those before you let it
listen on anything but your own computer.
"""

import argparse
import json
import secrets
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

import pandas as pd
import spacy

try:
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field, model_validator
except ImportError as error:
    print(f"This example needs FastAPI and Uvicorn: pip install fastapi uvicorn ({error})")
    raise SystemExit(0)

from secureml import anonymize, check_compliance, generate_synthetic_data
from secureml.compliance import get_nlp_model

Value = Union[str, int, float, bool, None]

# Pseudonyms are the same within one run of the server, but nobody can recompute them from a
# list of known names without this salt. Load it from a key store to keep it after a restart.
PSEUDONYM_SALT = secrets.token_hex(32)

# generate_synthetic_data seeds NumPy's global generator, so requests must take turns
synthetic_lock = threading.Lock()


# Define API models
class Column(BaseModel):
    name: str
    data: List[Value]


class DatasetRequest(BaseModel):
    columns: List[Column] = Field(min_length=1)
    sensitive_columns: Optional[List[str]] = None

    @model_validator(mode="after")
    def check_columns(self):
        names = [column.name for column in self.columns]
        if len(set(names)) < len(names):
            raise ValueError("column names must be unique")
        if len({len(column.data) for column in self.columns}) > 1:
            raise ValueError("all columns must have the same number of values")
        unknown = set(self.sensitive_columns or []) - set(names)
        if unknown:
            raise ValueError(f"unknown sensitive_columns: {sorted(unknown)}")
        return self


class AnonymizationRequest(DatasetRequest):
    method: Literal["k-anonymity", "pseudonymization", "data-masking"] = "k-anonymity"
    k: int = Field(default=5, ge=2)

    @model_validator(mode="after")
    def check_sensitive_columns(self):
        # k-anonymity returns the sensitive columns unchanged. Do not let automatic
        # detection decide which columns that applies to.
        if self.method == "k-anonymity" and self.sensitive_columns is None:
            raise ValueError("k-anonymity needs sensitive_columns")
        return self


class SyntheticDataRequest(DatasetRequest):
    # The neural network methods (gan, sdv-ctgan, sdv-tvae) are too slow for a web request
    method: Literal["simple", "statistical", "copula", "sdv-copula"] = "simple"
    num_samples: int = Field(default=100, ge=1, le=10000)
    seed: Optional[int] = Field(default=None, ge=0, lt=2**32)


class ComplianceRequest(DatasetRequest):
    regulation: Literal["GDPR", "CCPA", "HIPAA", "LGPD"] = "GDPR"
    # Pydantic reserves the name model_config, so only the JSON field is called that
    ml_model_config: Optional[Dict] = Field(default=None, alias="model_config")
    metadata: Optional[Dict] = None


class DatasetResponse(BaseModel):
    columns: List[str]
    data: List[Dict[str, Value]]
    message: str


class ComplianceResponse(BaseModel):
    regulation: str
    compliant: bool  # No issues were found by the automatic checks: not a legal conclusion
    issues_count: int
    warnings_count: int
    passed_checks_count: int
    issues: Optional[List[Dict]] = None
    warnings: Optional[List[Dict]] = None
    passed_checks: Optional[List[str]] = None
    message: str


# Initialize FastAPI app
app = FastAPI(
    title="SecureML API",
    description="API for privacy-preserving machine learning operations",
    version="0.1.0",
)


def request_to_dataframe(request: DatasetRequest) -> pd.DataFrame:
    """Convert an API request to a pandas DataFrame."""
    return pd.DataFrame({column.name: column.data for column in request.columns})


def dataframe_to_response(df: pd.DataFrame, message: str) -> DatasetResponse:
    """Convert a pandas DataFrame to an API response."""
    # JSON has no NaN: send missing values as null
    df = df.astype(object).where(df.notna(), None)
    return DatasetResponse(
        columns=df.columns.tolist(),
        data=df.to_dict(orient="records"),
        message=message,
    )


# The endpoints are plain functions, not "async def": FastAPI then runs them in threads, and
# a long calculation does not block the other requests.
@app.post("/anonymize", response_model=DatasetResponse)
def api_anonymize(request: AnonymizationRequest) -> DatasetResponse:
    """
    Anonymize a dataset using the specified method.

    With k-anonymity, the sensitive columns are returned unchanged and all other columns are
    generalized. Leave names, e-mail addresses and other direct identifiers out of the request.
    The other methods replace the values of the sensitive columns.

    Example:
    ```
    {
        "columns": [
            {"name": "age", "data": [30, 32, 51, 58]},
            {"name": "city", "data": ["Lyon", "Lyon", "Nice", "Nice"]},
            {"name": "income", "data": [50000, 60000, 52000, 71000]}
        ],
        "sensitive_columns": ["income"],
        "method": "k-anonymity",
        "k": 2
    }
    ```
    """
    options = {}
    if request.method == "pseudonymization":
        # Preserving the format would keep the initials of names and the domain of e-mails
        options = {"strategy": "deterministic", "salt": PSEUDONYM_SALT, "preserve_format": False}
    try:
        result = anonymize(
            request_to_dataframe(request),
            method=request.method,
            k=request.k,
            sensitive_columns=request.sensitive_columns,
            **options,
        )
    except ValueError as e:
        # Other errors are bugs: FastAPI answers "500" without showing any details
        raise HTTPException(status_code=400, detail=str(e))

    message = f"Applied {request.method}."
    if request.method == "k-anonymity":
        message += f" Unchanged sensitive columns: {', '.join(request.sensitive_columns)}."
    return dataframe_to_response(result, message)


@app.post("/synthetic", response_model=DatasetResponse)
def api_synthetic(request: SyntheticDataRequest) -> DatasetResponse:
    """
    Generate synthetic data based on the provided template dataset.

    Synthetic data has no formal privacy guarantee: rare values can still reveal something.

    Example:
    ```
    {
        "columns": [
            {"name": "age", "data": [30, 25, 40, 35, 50]},
            {"name": "income", "data": [50000, 60000, 70000, 55000, 65000]}
        ],
        "method": "statistical",
        "num_samples": 10,
        "seed": 42
    }
    ```
    """
    try:
        with synthetic_lock:
            result = generate_synthetic_data(
                request_to_dataframe(request),
                method=request.method,
                num_samples=request.num_samples,
                sensitive_columns=request.sensitive_columns,
                seed=request.seed,
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:  # sdv-copula needs an optional package
        raise HTTPException(status_code=501, detail=str(e))

    return dataframe_to_response(
        result, f"Generated {len(result)} synthetic samples using {request.method} method."
    )


@app.post("/compliance", response_model=ComplianceResponse)
def api_compliance(request: ComplianceRequest) -> ComplianceResponse:
    """
    Check a dataset for common problems with a privacy regulation.

    Example:
    ```
    {
        "columns": [
            {"name": "name", "data": ["Ann Example", "Bo Sample"]},
            {"name": "email", "data": ["ann@example.com", "bo@example.com"]},
            {"name": "age", "data": [30, 25]}
        ],
        "regulation": "GDPR",
        "model_config": {
            "supports_forget_request": true
        },
        "metadata": {
            "consent_obtained": true,
            "data_storage_location": "EU"
        }
    }
    ```
    """
    report = check_compliance(
        {**(request.metadata or {}), "data": request_to_dataframe(request)},
        model_config=request.ml_model_config,
        regulation=request.regulation,
    )
    summary = report.summary()
    return ComplianceResponse(
        **summary,
        issues=report.issues or None,
        warnings=report.warnings or None,
        passed_checks=report.passed_checks or None,
        message=f"Compliance check completed for {request.regulation}.",
    )


@app.get("/")
def root():
    """Return a welcome message and version information."""
    return {
        "message": "Welcome to the SecureML API",
        "version": "0.1.0",
        "endpoints": [
            "/anonymize - Anonymize a dataset",
            "/synthetic - Generate synthetic data",
            "/compliance - Check compliance with privacy regulations",
        ],
    }


def prepare_language_model() -> None:
    """Load the spaCy model once, before the first request, and never download it."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "blank_model"
        spacy.blank("en").to_disk(path)
        get_nlp_model(str(path))  # Cached, so check_compliance uses it too
    print("en_core_web_sm is not installed: names of people in free text are not detected")


def call(url: str, body: Optional[dict] = None):
    """Send a request like any client would, and return the status and the JSON answer."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def try_endpoints(url: str) -> None:
    status, answer = call(url + "/")
    print(f"GET /            {status}  {answer['message']}")
    assert status == 200

    people = [
        {"name": "age", "data": [31, 32, 31, 33, 57, 58, 59, 59]},
        {"name": "city", "data": ["Lyon"] * 4 + ["Nice"] * 4},
        {"name": "income", "data": [41000, 52000, 38000, 61000, 47000, None, 75000, 58000]},
    ]
    body = {"columns": people, "sensitive_columns": ["income"], "k": 3}
    status, answer = call(url + "/anonymize", body)
    print(f"POST /anonymize  {status}  {answer['message']}")
    assert status == 200
    groups = Counter((row["age"], row["city"]) for row in answer["data"])
    # Ages are grouped into ranges, and each one is replaced by the lower end of its range
    for (age, city), size in groups.items():
        print(f"    {size} people: age group from {age:.0f}, city {city}")
    assert min(groups.values()) >= 3 and len(groups) == 2
    assert None in [row["income"] for row in answer["data"]]  # Missing values survive JSON

    names = {"name": "name", "data": ["Ann Example", "Bo Sample", "Ann Example"]}
    body = {"columns": [names], "sensitive_columns": ["name"], "method": "pseudonymization"}
    status, answer = call(url + "/anonymize", body)
    pseudonyms = [row["name"] for row in answer["data"]]
    print(f"POST /anonymize  {status}  {answer['message']} {pseudonyms}")
    assert status == 200 and not set(pseudonyms) & set(names["data"])
    assert pseudonyms[0] == pseudonyms[2] != pseudonyms[1]

    body = {"columns": people[:2], "method": "statistical", "num_samples": 20, "seed": 42}
    status, answer = call(url + "/synthetic", body)
    print(f"POST /synthetic  {status}  {answer['message']} First: {answer['data'][0]}")
    assert status == 200 and len(answer["data"]) == 20
    assert call(url + "/synthetic", body)[1] == answer  # Same seed, same data

    contacts = {"name": "email", "data": ["ann@example.com", "bo@example.com"]}
    body = {
        "columns": [contacts],
        "model_config": {"supports_forget_request": False},
        "metadata": {"consent_obtained": True, "data_storage_location": "EU"},
    }
    status, answer = call(url + "/compliance", body)
    print(f"POST /compliance {status}  {answer['issues_count']} issues:")
    for issue in answer["issues"]:
        print(f"    {issue['component']}: {issue['issue']}")
    assert status == 200 and not answer["compliant"]
    assert {"Dataset", "Model"} <= {issue["component"] for issue in answer["issues"]}

    status, answer = call(url + "/anonymize", {"columns": people, "k": 3})
    print(f"Bad request      {status}  {answer['detail'][0]['msg']}")
    assert status == 422


def run_demo() -> None:
    # Port 0 lets the system pick a free port
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, args=([listener],), daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("The server did not start")
                time.sleep(0.05)
            try_endpoints(url)
        finally:
            server.should_exit = True
            thread.join(timeout=15)
    assert not thread.is_alive()
    print("Server stopped. Use --serve to keep it running.")


def main() -> None:
    parser = argparse.ArgumentParser(description="SecureML API example")
    parser.add_argument("--serve", action="store_true", help="keep running until Ctrl+C")
    parser.add_argument("--port", type=int, default=8000, help="port for --serve")
    args = parser.parse_args()

    prepare_language_model()
    if args.serve:
        uvicorn.run(app, host="127.0.0.1", port=args.port)
    else:
        run_demo()


if __name__ == "__main__":
    main()
