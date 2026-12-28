"""Anonymize a folder of files with Polars, and keep going when some files are broken.

A delivery company receives a file of orders from each city every week. A nightly job prepares
them for an analyst: it drops names and phone numbers, applies k-anonymity, and writes one Parquet
file per input file. Real folders contain surprises, so

- a file that cannot be processed is reported and does not stop the others
- a failed file leaves no output, so that nobody takes a half-finished file for a good one
- an audit log records what happened to every file

Run it from any folder:

    python examples/use_cases/polars_batch_job.py
"""

import logging
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from secureml import AuditTrail, anonymize, get_audit_logs

K = 5
IDENTIFIERS = ["customer", "phone"]
QUASI_IDENTIFIERS = ["birth_date", "district", "household_size"]
ANSWERS = ["order_total"]
EXPECTED = set(IDENTIFIERS + QUASI_IDENTIFIERS + ANSWERS)


class RejectedFile(Exception):
    """The file must not be released. The message contains no values from the file."""


def make_orders(rows, rng):
    """Invent the orders of one city. Every row is another customer."""
    return pl.DataFrame(
        {
            "customer": [f"Customer {i:04d}" for i in range(rows)],
            "phone": [f"555-01{i % 100:02d}" for i in range(rows)],
            "birth_date": [date(1945, 1, 1) + timedelta(days=int(d)) for d in rng.integers(0, 21900, rows)],
            "district": rng.choice(["north", "center", "harbor"], rows).tolist(),
            "household_size": rng.integers(1, 5, rows).tolist(),
            "order_total": rng.gamma(4, 9, rows).round(2).tolist(),
        }
    )


def fill_inbox(inbox):
    rng = np.random.default_rng(8)
    make_orders(900, rng).write_parquet(inbox / "avon.parquet")
    make_orders(700, rng).write_csv(inbox / "brook.csv")
    make_orders(800, rng).drop("district").write_csv(inbox / "cliff.csv")  # A column is missing
    (inbox / "dale.parquet").write_bytes(b"upload interrupted")  # Not a Parquet file
    make_orders(3, rng).write_csv(inbox / "elm.csv")  # Too few people for k-anonymity
    make_orders(600, rng).with_columns(pl.lit("call after 6").alias("note")).write_csv(inbox / "fern.csv")


def read(path):
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, try_parse_dates=True)  # Otherwise dates would be treated as text


def anonymize_orders(orders):
    """Check the columns, then return a table in which every group has at least K customers."""
    missing, unknown = EXPECTED - set(orders.columns), set(orders.columns) - EXPECTED
    if missing or unknown:
        # A new column might hold personal data. Somebody has to decide what to do with it.
        raise RejectedFile(f"missing columns: {sorted(missing)}, unknown columns: {sorted(unknown)}")
    if orders.schema["birth_date"] != pl.Date:
        raise RejectedFile("birth_date contains values that are not dates")

    released = anonymize(
        orders.drop(IDENTIFIERS),
        method="k-anonymity",
        k=K,
        sensitive_columns=ANSWERS,
        quasi_identifier_columns=QUASI_IDENTIFIERS,
    )
    if released.is_empty():
        raise RejectedFile(f"fewer than {K} customers, nothing can be released")
    # Check the result itself instead of relying on the function that produced it
    smallest = released.group_by(QUASI_IDENTIFIERS).len()["len"].min()
    if smallest < K:
        raise RejectedFile(f"a group has only {smallest} customers")
    # The original order could identify rows. Sorting removes it, whereas a shuffle with a known
    # seed could be undone.
    return released.sort(QUASI_IDENTIFIERS + ANSWERS), smallest


def process(path, outbox, log_dir):
    """Process one file. Returns None, or the reason why it failed."""
    audit = AuditTrail(f"anonymize_{path.stem}", log_dir=str(log_dir), context={"file": path.name})
    unfinished = outbox / f"{path.stem}.tmp"
    try:
        orders = read(path)
        audit.log_data_access(path.name, orders.columns, orders.height, purpose="weekly statistics")
        released, smallest = anonymize_orders(orders)
        released.write_parquet(unfinished)
        unfinished.replace(outbox / f"{path.stem}.parquet")  # Appears completely or not at all
        audit.log_data_transformation(
            "k-anonymity",
            path.name,
            f"{path.stem}.parquet",
            {"k": K, "smallest_group": smallest, "rows_in": orders.height, "rows_out": released.height},
        )
        audit.close("completed")
        return None
    except Exception as error:  # Any problem concerns this file only
        unfinished.unlink(missing_ok=True)
        # Messages of parsers can quote values from the file, so the log gets only our own messages
        reason = str(error) if isinstance(error, RejectedFile) else "the file cannot be read or written"
        audit.log_error(type(error).__name__, reason)
        audit.close("failed")
        return f"{type(error).__name__}: {reason}"


def main():
    logging.getLogger("secureml.audit").propagate = False  # Audit events go to the files only

    with tempfile.TemporaryDirectory() as folder:
        inbox, outbox, logs = (Path(folder) / name for name in ("inbox", "outbox", "logs"))
        inbox.mkdir()
        outbox.mkdir()
        fill_inbox(inbox)

        failures = {}
        for path in sorted(inbox.iterdir()):
            reason = process(path, outbox, logs)
            print(f"{path.name:<14}{'FAILED  ' + reason if reason else 'ok'}")
            if reason:
                failures[path.name] = reason

        outputs = sorted(path.name for path in outbox.iterdir())
        print(f"\nWritten: {', '.join(outputs)}")
        assert outputs == ["avon.parquet", "brook.parquet"]
        assert set(failures) == {"cliff.csv", "dale.parquet", "elm.csv", "fern.csv"}

        # The analyst reads all files at once
        released = pl.concat([pl.read_parquet(outbox / name) for name in outputs], how="vertical_relaxed")
        print("\nReleased rows:")
        with pl.Config(ascii_tables=True, tbl_hide_dataframe_shape=True):
            print(released.head(4))
        assert not set(IDENTIFIERS) & set(released.columns)
        assert released.group_by(QUASI_IDENTIFIERS).len()["len"].min() >= K
        print(f"Mean order total: {released['order_total'].mean():.2f}")

        events = get_audit_logs(log_dir=str(logs))
        closed = {event["file"]: event["status"] for event in events if event["event_type"] == "audit_closed"}
        print("\nAudit log:", ", ".join(f"{name} {status}" for name, status in sorted(closed.items())))
        assert len(closed) == 6 and {name for name, status in closed.items() if status == "failed"} == set(failures)

    print(f"\n{len(failures)} files need attention. A real job should end with exit code 1 now.")
    print("If the same customer can appear in several weeks, protect all weeks together: each file is")
    print("k-anonymous on its own, but a customer who is in many files can stand out.")


if __name__ == "__main__":
    main()
