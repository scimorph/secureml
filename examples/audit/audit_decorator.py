"""
Audit functions with the audit_function decorator.

A clinic removes patient identifiers from two weekly files. The decorator records each call,
its result or its error, and its duration. Shows a successful call, a failed call, nested
audited functions, and how personal data can end up in the log by accident.

Run it with:
    python examples/audit/audit_decorator.py

No optional extras are needed.
"""

import logging
import tempfile

import pandas as pd

from secureml import audit_function, get_audit_logs

FILES = {
    "week_01": pd.DataFrame({
        "name": ["Ann Example", "Bo Sample", "Cy Placeholder"],
        "email": ["ann@example.com", "bo@example.com", "cy@example.com"],
        "blood_pressure": [121, 135, 118],
    }),
    # The export of this week went wrong: a column is missing
    "week_02": pd.DataFrame({"name": ["Di Specimen"], "blood_pressure": [127]}),
}


def build_steps(log_dir):
    """
    Create the audited functions.

    The decorator needs its log folder when the function is defined. A real project would
    decorate its functions at module level and take the folder from its settings.
    """
    cleaned = {}

    # Arguments and results are written to the log as text. These functions therefore take
    # and return a file name or a count, never the patient table itself.
    @audit_function(operation_name="remove_identifiers", log_dir=log_dir, regulations=["HIPAA"])
    def remove_identifiers(file_name):
        """Drop the direct identifiers and return the number of records."""
        table = FILES[file_name].drop(columns=["name", "email"])
        cleaned[file_name] = table
        return len(table)

    # Without an operation name, the name of the function is used
    @audit_function(log_dir=log_dir, regulations=["HIPAA"])
    def process_file(file_name, *, requested_by):
        records = remove_identifiers(file_name)
        return f"{file_name}: {records} records"

    return process_file, cleaned


def show(events):
    for event in events:
        detail = {
            "function_call": lambda e: f"args={e['args']} kwargs={e['kwargs']}",
            "function_return": lambda e: f"result={e['result']}",
            "error": lambda e: f"{e['error_type']}: {e['message']}",
            "audit_closed": lambda e: f"status={e['status']}",
        }.get(event["event_type"], lambda e: "")(event)
        print(f"  {event['operation_name']:<19}{event['event_type']:<16}{detail}")


def new_events(log_dir, known=()):
    """
    Read the trails of new calls, one trail after the other.

    Every call writes a log file of its own. Do not rely on timestamps to merge them into
    one exact sequence: fast calls can get equal timestamps.
    """
    seen = {event["operation_id"] for event in known}
    return [event for event in get_audit_logs(log_dir=log_dir) if event["operation_id"] not in seen]


def main():
    # Events also go to the "secureml" console logger. Keep them in the files only.
    logging.getLogger("secureml.audit").propagate = False

    with tempfile.TemporaryDirectory() as log_dir:
        process_file, cleaned = build_steps(log_dir)
        assert process_file.__name__ == "process_file"  # The decorator keeps name and docstring

        print("1. A successful call, with an audited function inside another")
        summary = process_file("week_01", requested_by="analyst_12")
        assert summary == "week_01: 3 records"  # The result reaches the caller unchanged
        assert list(cleaned["week_01"].columns) == ["blood_pressure"]
        success = new_events(log_dir)
        show(success)

        # Both calls have a trail of their own. The log does not link them: here the shared
        # file name in the arguments tells which inner call belongs to which outer call.
        assert len({event["operation_id"] for event in success}) == 2
        assert [e["status"] for e in success if e["event_type"] == "audit_closed"] == ["completed"] * 2
        assert all(e["execution_time"] >= 0 for e in success if e["event_type"] == "function_return")

        print("\n2. A failed call: the error is logged by both functions and still raised")
        try:
            process_file("week_02", requested_by="analyst_12")
        except KeyError as error:
            print(f"  caller received KeyError: {error}")
        else:
            raise AssertionError("the decorator must not hide the error")
        assert "week_02" not in cleaned
        failure = new_events(log_dir, known=success)
        show(failure)
        assert [e["error_type"] for e in failure if e["event_type"] == "error"] == ["KeyError"] * 2
        assert [e["status"] for e in failure if e["event_type"] == "audit_closed"] == ["error"] * 2

    print("\n3. What to avoid: passing personal data to an audited function")
    with tempfile.TemporaryDirectory() as log_dir:
        @audit_function(log_dir=log_dir)
        def count_patients(table):
            return len(table)

        count_patients(FILES["week_01"])
        call = next(e for e in get_audit_logs(log_dir=log_dir) if e["event_type"] == "function_call")
        leaked = [email for email in FILES["week_01"]["email"] if email in call["args"]]
        print(f"  e-mail addresses copied into the log: {len(leaked)} of {len(FILES['week_01'])}")
        # Pandas shortens the text of large tables, but the first and last rows still show
        assert len(leaked) == 3

    print("  Pass a file name or an ID instead, and keep personal data out of results and")
    print("  error messages too: the decorator writes all three to a plain text file.")


if __name__ == "__main__":
    main()
