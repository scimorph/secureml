"""Look at the regulation presets and the isolated environment from the command line.

A data team wants to see which rules SecureML's compliance checks work with, and keep a copy
next to its own documentation, so that a change after an upgrade shows up in a review.
The script runs these commands and uses their output:

    secureml presets list
    secureml presets show gdpr --field special_categories
    secureml presets show hipaa --output hipaa.json
    secureml environments info

The last one tells whether the separate Python environment for TensorFlow Privacy exists. It
only looks; `secureml environments setup-tf-privacy` would create it, which downloads
TensorFlow and needs Python 3.11, so this example does not run it.

Run it from any folder:

    python examples/cli/presets_and_environment.py
"""

import json
import tempfile
from pathlib import Path

from click.testing import CliRunner, Result

from secureml import cli, load_preset

# Columns of an invented table that the team wants to look up
COLUMNS = ["member_number", "ethnicity", "email", "favourite_colour"]


def secureml(*args: str) -> Result:
    """Run a secureml command inside this process, which is faster than starting a new one."""
    print("\n$ secureml " + " ".join(Path(a).name if Path(a).is_absolute() else a for a in args))
    return CliRunner().invoke(cli, list(args))


def main() -> None:
    result = secureml("presets", "list")
    print(result.output.rstrip())
    assert result.exit_code == 0
    names = [line[2:] for line in result.output.splitlines() if line.startswith("- ")]
    assert {"ccpa", "gdpr", "hipaa", "lgpd"} <= set(names)

    # Lists and groups are printed as JSON, so other programs can read them
    lists = {}
    for field in ["personal_data_identifiers", "special_categories"]:
        result = secureml("presets", "show", "gdpr", "--field", field)
        assert result.exit_code == 0
        lists[field] = json.loads(result.output)
        print(f"{len(lists[field])} entries: {', '.join(lists[field][:5])}, ...")

    print("\nThe team's columns:")
    for column in COLUMNS:
        found = [field for field, entries in lists.items() if column in entries]
        print(f"  {column:<18}{found[0] if found else 'not named in the preset'}")
    assert "ethnicity" in lists["special_categories"]
    assert "email" in lists["personal_data_identifiers"]
    print("Not named does not mean harmless: a member number identifies a person too.")

    # A dot leads to a field inside a group; a single value is printed as plain text
    field = "data_minimization.retention_period"
    result = secureml("presets", "show", "gdpr", "--field", field)
    print(result.output.rstrip())
    assert result.exit_code == 0 and result.output.strip() == "no longer than necessary"

    with tempfile.TemporaryDirectory() as folder:
        # Without --field, --output saves the whole preset
        path = Path(folder) / "hipaa.json"
        result = secureml("presets", "show", "hipaa", "--output", str(path))
        assert result.exit_code == 0
        saved = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.name}: {path.stat().st_size} bytes with {', '.join(list(saved)[:4])}, ...")
        assert saved == load_preset("hipaa")

        # A misspelled name is an error with exit code 1, so a script notices it
        path = Path(folder) / "typo.json"
        for args in (["gdrp"], ["gdpr", "--field", "special_category"]):
            result = secureml("presets", "show", *args, "--output", str(path))
            print(f"exit code {result.exit_code}, {result.output.strip()}")
            assert result.exit_code == 1 and not path.exists()

    # If the environment exists, this imports TensorFlow in it, which can take a minute
    result = secureml("environments", "info")
    # The path contains the name of the user's home folder, so shorten it here
    print(result.output.rstrip().replace(str(Path.home()), "~"))
    assert result.exit_code == 0
    ready = "(Installed and valid)" in result.output
    assert ready or "setup-tf-privacy" in result.output
    print("Only differentially private training of TensorFlow models uses this environment.")
    print("PyTorch models do not need it.")

    print("\nThe presets are simplified checklists for SecureML's checks, not the text of the laws.")


if __name__ == "__main__":
    main()
