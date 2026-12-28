"""
Block the release of a dataset in a CI pipeline if the compliance check finds problems.

The script checks a CSV file and ends with an exit code that every CI system understands:
0 = release, 1 = blocked, 2 = the check could not run. Issues block from a chosen severity
on; lower ones and warnings are only reported. As the library does not look at how unique the
rows are, the gate adds its own check of the smallest group of people with equal details.

Without arguments it runs the gate on three invented files:

    python examples/compliance/release_gate.py

In a pipeline:

    python release_gate.py survey.csv --metadata survey.json --quasi-id age_band --quasi-id region

Optional: python -m spacy download en_core_web_sm   (finds people and places in free text)
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from secureml import check_compliance
from secureml.compliance import get_nlp_model

SEVERITIES = ["low", "medium", "high"]
RELEASE, BLOCKED, CHECK_FAILED = 0, 1, 2


def prepare_language_model():
    """Without en_core_web_sm the library would try to download it. Use an empty model instead."""
    if spacy.util.is_package("en_core_web_sm"):
        get_nlp_model()
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "blank_model"
        spacy.blank("en").to_disk(path)
        get_nlp_model(str(path))  # cached, so check_compliance uses it too
    print("Note: en_core_web_sm is not installed, so names in free text are not detected.")


def find_problems(table, metadata, regulation, quasi_ids, k):
    """Return (severity, text) for everything that was found. Warnings have the severity 'warning'."""
    # By default the library reads 100 random rows of each text column. A gate has to give the
    # same answer every time and must not miss a rare value, so let it read all rows.
    facts = {name: value for name, value in metadata.items() if name != "model_config"}
    report = check_compliance(
        {**facts, "data": table},
        model_config=metadata.get("model_config"),
        regulation=regulation,
        max_samples=len(table),
    )
    problems = [(issue["severity"], f"{issue['component']}: {issue['issue']}") for issue in report.issues]
    problems += [("warning", f"{item['component']}: {item['warning']}") for item in report.warnings]

    if quasi_ids:
        smallest = table.groupby(quasi_ids, dropna=False).size().min()
        if smallest < k:
            problems.append(("high", f"Rows: a group of {smallest} with the same {', '.join(quasi_ids)}; need {k}"))
    else:
        problems.append(("warning", "Rows: without --quasi-id, nobody checked for unique people"))
    return problems


def run_gate(file, metadata_file, regulation, block_at, quasi_ids, k):
    """Check one file, print the result and return the exit code."""
    try:
        table = pd.read_csv(file)
        metadata = json.loads(Path(metadata_file).read_text(encoding="utf-8")) if metadata_file else {}
        if table.empty:
            raise ValueError("the file has no rows")
        problems = find_problems(table, metadata, regulation, quasi_ids, k)
    except Exception as error:
        # A gate must fail closed: no result is not a good result
        print(f"  CHECK FAILED: {type(error).__name__}: {error}")
        return CHECK_FAILED

    blocking = SEVERITIES[SEVERITIES.index(block_at):]
    for severity, text in problems:
        print(f"  {'BLOCKS' if severity in blocking else 'note':<7}[{severity}] {text}")
    blocked = any(severity in blocking for severity, _ in problems)
    print("  BLOCKED" if blocked else "  RELEASE: nothing found that blocks")
    return BLOCKED if blocked else RELEASE


def make_survey(n=400):
    """An invented survey of cyclists. One of 400 answers contains an e-mail address."""
    rng = np.random.default_rng(8)
    answers = np.full(n, "more bike lanes please", dtype=object)
    answers[137] = "write to rider137@example.com"
    return pd.DataFrame({
        "age_band": rng.choice(["18-34", "35-54", "55+"], n),
        "region": rng.choice(["North", "South", "East"], n),
        "trips": rng.poisson(12, n),
        "answer": answers,
    })


def demo():
    survey = make_survey()
    without_text = survey.drop(columns="answer")
    # One person from a region where nobody else took part
    lonely = without_text.copy()
    lonely.loc[0, "region"] = "West"

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        facts = {"consent_obtained": True, "data_storage_location": "EU"}
        # Describe a model as well if one is released together with the data
        model = {"model_config": {"supports_forget_request": False}}
        (folder / "data.json").write_text(json.dumps(facts), encoding="utf-8")
        (folder / "model.json").write_text(json.dumps({**facts, **model}), encoding="utf-8")

        def gate(name, table, metadata=None, *options):
            file = folder / f"{name}.csv"
            if table is not None:
                table.to_csv(file, index=False)
            print(f"\n{' '.join([file.name, metadata or '(no metadata)', *options])}")
            if metadata:
                options = (*options, f"--metadata={folder / metadata}")
            code = main([str(file), "--quasi-id=age_band", "--quasi-id=region", *options])
            print(f"  exit code {code}")
            return code

        # The hidden e-mail address is found because the gate reads every row
        assert gate("with_free_text", survey, "data.json") == BLOCKED
        # The library finds nothing here: one unique person is only visible in the groups
        assert gate("with_unique_person", lonely, "data.json") == BLOCKED
        assert gate("ready", without_text, "data.json") == RELEASE
        # A model that cannot forget a person is an issue of medium severity
        assert gate("ready", without_text, "model.json") == BLOCKED
        assert gate("ready", without_text, "model.json", "--block-at=high") == RELEASE
        # Without metadata there is a warning about consent, which does not block
        assert gate("ready", without_text) == RELEASE
        # A wrong file name or regulation must not look like a pass
        assert gate("misspelled", None) == CHECK_FAILED
        assert gate("ready", without_text, "data.json", "--regulation=GDRP") == CHECK_FAILED

    print("\nAn open gate means that these checks found nothing, not that the data is anonymous or")
    print("that the release is lawful. The metadata is taken on trust. Let a person decide as well.")
    return RELEASE


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Block a dataset release on compliance issues")
    parser.add_argument("file", nargs="?", help="CSV file to check; without it, a demonstration runs")
    parser.add_argument("--metadata", help="JSON file with facts such as consent, storage location, model_config")
    parser.add_argument("--regulation", default="GDPR")
    parser.add_argument("--block-at", choices=SEVERITIES, default="medium", help="lowest severity that blocks")
    parser.add_argument("--quasi-id", action="append", default=[], help="column that could help to identify a person")
    parser.add_argument("--k", type=int, default=5, help="smallest group allowed")
    options = parser.parse_args(arguments)

    if arguments is None:
        prepare_language_model()
    if options.file is None:
        return demo()
    return run_gate(
        options.file, options.metadata, options.regulation, options.block_at, options.quasi_id, options.k
    )


if __name__ == "__main__":
    sys.exit(main())
