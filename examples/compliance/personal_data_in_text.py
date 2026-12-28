"""
Look for personal and health data in free text columns, and see what the search misses.

identify_personal_data and identify_phi are the search behind check_compliance. They look at
column names and at a random sample of the text. This example shows how to read the result, why
max_samples matters, and which texts pass or raise a false alarm.

Run:  python examples/compliance/personal_data_in_text.py
Optional: python -m spacy download en_core_web_sm   (finds people, places and dates in text)
"""

import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml.compliance import get_nlp_model, identify_personal_data, identify_phi

ROWS = 1000


def prepare_language_model(folder):
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return True
    path = Path(folder) / "blank_model"
    spacy.blank("en").to_disk(path)
    get_nlp_model(str(path))  # cached, so the functions below use it too
    print("Note: en_core_web_sm is not installed, so names and places in text are not detected.\n")
    return False


def show(title, result):
    print(title)
    print(f"  columns:  {', '.join(result['columns']) or '-'}")
    for finding in sorted(result["content_findings"]) or ["-"]:
        print(f"  content:  {finding}")
    print()


def pattern_findings(result):
    """The findings by pattern; those of the language model depend on the installed model."""
    return {text for text in result["content_findings"] if "contains possible" in text}


def check_single_text(text, search=identify_personal_data):
    return pattern_findings(search(pd.DataFrame({"message": [text]})))


def main():
    with tempfile.TemporaryDirectory() as folder:
        has_language_model = prepare_language_model(folder)

    # 1. What is found, and how the result is built
    tickets = pd.DataFrame({
        "email": ["kim@example.com", "lee@example.com", "sam@example.com"],
        "message": [
            "Please call me at 555-555-0134 before noon",
            "Robert Miller from Chicago wants a refund",
            "My second address is lee.private@example.com",
        ],
    })
    result = identify_personal_data(tickets)
    show("1. Support tickets, identify_personal_data", result)
    # A column with a telling name is reported by name, and its content is not read
    assert result["columns"] == ["email"]
    assert pattern_findings(result) == {
        "message: contains possible phone", "message: contains possible email"
    }
    assert any("entity" in text for text in result["content_findings"]) == has_language_model

    notes = pd.DataFrame({
        "visit_note": [
            "MRN 1234567, seen on 03/14/2025, diagnosis E11.9",
            "Send the results to kim@example.com",
        ]
    })
    result = identify_phi(notes)
    show("2. Visit notes, identify_phi", result)
    assert {f"visit_note: contains possible {kind}" for kind in ("mrn", "date", "icd10", "email")} \
        <= pattern_findings(result)

    # 3. One phone number in 1000 rows. Only max_samples random rows are read (default 100).
    messages = np.full(ROWS, "Thanks, everything works again", dtype=object)
    messages[617] = "Still broken, call 555-555-0177"
    table = pd.DataFrame({"message": messages})
    np.random.seed(0)  # the sample is drawn with NumPy's global random state
    runs = 10
    print(f"3. One phone number in {ROWS} rows")
    found = {}
    for max_samples in (100, 200):
        found[max_samples] = sum(
            "message: contains possible phone"
            in identify_personal_data(table, max_samples=max_samples)["content_findings"]
            for _ in range(runs)
        )
        print(f"  max_samples={max_samples}: found in {found[max_samples]} of {runs} runs "
              f"(expected: {max_samples / ROWS:.0%} of all runs)")
    all_rows = identify_personal_data(table, max_samples=len(table))
    print(f"  max_samples=len(table): found: {bool(pattern_findings(all_rows))}\n")
    assert max(found.values()) < runs
    assert pattern_findings(all_rows) == {"message: contains possible phone"}

    # 4. Reading every row does not help if the text does not match a pattern
    print("4. Personal data that no pattern matches")
    for text in ("write to kim at example dot com", "my number is 555-0134",
                 "I am the only dentist in Hilltop", "I live at 12 Example Street"):
        assert not check_single_text(text), text
        print(f"  not found:   {text}")
    print("\n5. False alarms")
    for text, search in (("order 2025000417 has arrived", identify_personal_data),
                         ("seat B12 is broken", identify_phi)):
        kinds = sorted(finding.split("possible ")[1] for finding in check_single_text(text, search))
        assert kinds, text
        print(f"  '{text}' -> {', '.join(kinds)} ({search.__name__})")
    health = identify_phi(pd.DataFrame({"message": ["the latest update works"]}))["content_findings"]
    assert "message: contains health-related term 'test'" in health
    print("  'the latest update works' -> health-related term 'test', as part of 'latest'")

    # 6. The result names the column, not the rows. A search of your own finds them.
    phone = re.compile(r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
    rows = table.index[table["message"].str.contains(phone)].tolist()
    table["message"] = table["message"].str.replace(phone, "[PHONE]", regex=True)
    after = identify_personal_data(table, max_samples=len(table))
    print(f"\n6. Rows with a phone number: {rows}. After replacing it: {table['message'][rows[0]]}")
    assert rows == [617] and not pattern_findings(after)

    print("\nAn empty result is no proof that a text is free of personal data. If you do not need")
    print("the text, drop the column; otherwise have people read a sample as well.")


if __name__ == "__main__":
    main()
