"""
A small web service that k-anonymizes patient records, tested without starting a server.

A clinic's systems send batches of records and get back a table that can go to researchers.
Most of the code is about what a service must refuse: unknown fields, impossible values, a
patient who appears twice, batches that are too small, and a k that is too weak. The tests
at the end run inside this process with FastAPI's TestClient.

Run:       python examples/use_cases/anonymization_service.py
Requires:  pip install fastapi httpx
See examples/api_server.py for a service that listens on a port.
"""

import random
from collections import Counter
from typing import List, Literal, Union

import numpy as np
import pandas as pd

try:
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
except (ImportError, RuntimeError) as error:  # TestClient raises RuntimeError without httpx
    print(f"This example needs FastAPI and httpx: pip install fastapi httpx ({error})")
    raise SystemExit(0)

from secureml import anonymize

MIN_K = 5  # the service decides how weak the protection may get, not the caller
MAX_RECORDS = 5000
QUASI_IDENTIFIERS = ["age", "city"]


class Record(BaseModel):
    # Refuse unknown fields: a new "name" column must not slip through unprotected
    model_config = ConfigDict(extra="forbid", strict=True)

    patient_id: str = Field(pattern=r"^P\d{6}$")
    age: int = Field(ge=0, le=120)
    city: str = Field(min_length=1, max_length=50)
    diagnosis: Literal["asthma", "diabetes", "migraine", "none"]


class ReleaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: int = Field(default=MIN_K, ge=MIN_K, le=100)
    records: List[Record] = Field(max_length=MAX_RECORDS)

    @field_validator("records")
    @classmethod
    def one_record_per_patient(cls, records):
        # k-anonymity counts rows. Five rows of one patient would look like a group of five.
        if len({record.patient_id for record in records}) < len(records):
            raise ValueError("each patient may appear only once in a batch")
        return records

    @model_validator(mode="after")
    def enough_records(self):
        if len(self.records) < 2 * self.k:
            raise ValueError("a batch needs at least 2 * k records")
        return self


class ReleasedRecord(BaseModel):
    age: Union[float, str]  # lower end of the age range, or "[SUPPRESSED]"
    city: str
    diagnosis: str


class ReleaseResponse(BaseModel):
    k: int
    records: List[ReleasedRecord]
    suppressed: int
    removed: int


app = FastAPI(title="Anonymization service")


@app.exception_handler(RequestValidationError)
def explain_without_echo(request: Request, error: RequestValidationError):
    """FastAPI normally repeats the rejected input, which would put patient data into logs."""
    problems = [{"field": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in error.errors()]
    return JSONResponse(status_code=422, content={"problems": problems})


@app.post("/release")
def release(request: ReleaseRequest) -> ReleaseResponse:
    table = pd.DataFrame([record.model_dump() for record in request.records])
    released = anonymize(
        table.drop(columns="patient_id"),  # a direct identifier has no place in the release
        method="k-anonymity",
        k=request.k,
        sensitive_columns=["diagnosis"],
        quasi_identifier_columns=QUASI_IDENTIFIERS,
    )
    rows = released.to_dict("records")
    # In the original order, whoever knows the input order could match every row
    random.SystemRandom().shuffle(rows)
    return ReleaseResponse(
        k=request.k,
        records=rows,
        suppressed=int((released["city"] == "[SUPPRESSED]").sum()),
        removed=len(table) - len(released),
    )


def make_records(n=300, seed=9):
    rng = np.random.default_rng(seed)
    return [
        {
            "patient_id": f"P{i:06d}",
            "age": int(rng.integers(18, 90)),
            "city": str(rng.choice(["Rivertown", "Lakeside", "Hilltop"], p=[0.6, 0.38, 0.02])),
            "diagnosis": str(rng.choice(["asthma", "diabetes", "migraine", "none"])),
        }
        for i in range(n)
    ]


def check_release(client, records):
    answer = client.post("/release", json={"records": records, "k": 5})
    assert answer.status_code == 200, answer.text
    body = answer.json()
    groups = Counter((row["age"], row["city"]) for row in body["records"])
    print(f"Accepted: {len(records)} records in, {len(body['records'])} out, "
          f"{body['suppressed']} suppressed, {body['removed']} removed")
    print(f"  {len(groups)} groups, the smallest has {min(groups.values())} people")
    assert min(groups.values()) >= 5
    assert len(body["records"]) + body["removed"] == len(records)
    assert "P000" not in answer.text and all(set(row) == {"age", "city", "diagnosis"} for row in body["records"])


def check_rejections(client, records):
    def changed(**fields):
        return [{**records[0], **fields}] + records[1:]

    bad_requests = {
        "unknown field": {"records": changed(name="Test Person")},
        "impossible age": {"records": changed(age=430)},
        "age as text": {"records": changed(age="43")},
        "malformed ID": {"records": changed(patient_id="Test Person")},
        "patient twice": {"records": records + [records[0]]},
        "too few records": {"records": records[:9]},
        "weak k": {"records": records, "k": 2},
        "too many records": {"records": make_records(MAX_RECORDS + 1)},
    }
    print("\nRejected with status 422:")
    for name, body in bad_requests.items():
        answer = client.post("/release", json=body)
        assert answer.status_code == 422, f"{name} was accepted"
        assert "Test Person" not in answer.text, "the error repeats personal data"
        problem = answer.json()["problems"][0]
        print(f"  {name:17} {problem['field']}: {problem['problem']}")


def main():
    records = make_records()
    with TestClient(app) as client:
        check_release(client, records)
        check_rejections(client, records)
    print("\nBefore real use, add a login, HTTPS and a limit for the request size. Also beware of")
    print("repeated releases: two k-anonymous versions of overlapping batches can be compared, and")
    print("a group whose members all have the same diagnosis still reveals it.")


if __name__ == "__main__":
    main()
