"""
Use the regulation presets as data: compare regulations and plan a model for several markets.

A fitness app is about to launch in the EU, Brazil and California, and has a project with a US
hospital. Before anybody writes code, the team wants to see where the rules differ, what the
model must be able to do, and which facts it has to record. check_compliance works with the same
presets, but uses only a part of their entries.

Shows list_available_presets, load_preset and get_preset_field.

Run:  python examples/compliance/regulation_presets.py
"""

import copy

import pandas as pd

from secureml import get_preset_field, list_available_presets, load_preset

# The presets follow the wording of each law, so the same topic can have another name
TOPICS = {
    "delete a person's data": {
        "gdpr": "model_requirements.right_to_be_forgotten",
        "ccpa": "model_requirements.supports_deletion_request",
        "lgpd": "model_requirements.supports_deletion_request",
    },
    "hand over data (portability)": {
        "gdpr": "model_requirements.data_portability",
        "ccpa": "model_requirements.supports_data_portability",
        "lgpd": "model_requirements.supports_portability_request",
    },
    "correct a person's data": {
        "gdpr": "model_requirements.right_to_rectification",
        "lgpd": "model_requirements.supports_correction_request",
    },
    "log what happens to data": {"hipaa": "model_requirements.audit_logging"},
}

# Where each preset names metadata entries. check_compliance reads some of them, the others are
# for your own records.
METADATA_FIELDS = {
    "gdpr": ["consent.metadata_fields"],
    "ccpa": [
        "data_handling.contains_ca_residents_field",
        "data_handling.data_sharing_disclosure_field",
        "data_handling.ccpa_disclosure_field",
    ],
    "hipaa": ["data_management.data_encrypted_field", "data_management.deidentification_method_field"],
    "lgpd": ["legal_bases.metadata_fields", "security.metadata_fields", "documentation.metadata_fields"],
}


def require(regulation, path):
    """get_preset_field returns None for unknown names. A typo must not look like 'no such rule'."""
    value = get_preset_field(regulation, path)
    if value is None:
        raise KeyError(f"{regulation}: no field {path!r}")
    return value


def main():
    regulations = list_available_presets()
    print("1. Available presets")
    for name in regulations:
        info = load_preset(name)["regulation"]
        since = info.get("effective_date") or info["privacy_rule_effective"]  # HIPAA has three dates
        print(f"  {name:<6} {info['description']} (since {since})")
    assert {"gdpr", "ccpa", "hipaa", "lgpd"} <= set(regulations)

    print("\n2. What the presets ask of a model ('-': this preset has no such entry)")
    table = pd.DataFrame(
        {
            regulation: {
                topic: "yes" if regulation in paths and require(regulation, paths[regulation]) else "-"
                for topic, paths in TOPICS.items()
            }
            for regulation in regulations
        }
    )
    print(table.to_string())
    assert (table.loc["delete a person's data", ["gdpr", "ccpa", "lgpd"]] == "yes").all()
    print("  '-' does not mean that the law is silent. California, for example, added a right to")
    print("  correction in 2023, which the preset does not contain.")

    print("\n3. Metadata to record for a launch in all markets, as named in the presets")
    needed = {}
    for regulation, paths in METADATA_FIELDS.items():
        for path in paths:
            fields = require(regulation, path)
            # Some presets hold one name, others a list
            for field in [fields] if isinstance(fields, str) else fields:
                needed.setdefault(field, []).append(regulation)
    for field, wanted_by in needed.items():
        print(f"  {field:<34}{', '.join(wanted_by)}")
    assert needed["data_encrypted"] == ["hipaa", "lgpd"], "one entry serves two regulations"

    print("\n4. Column names: every preset has its own list")
    lists = {
        "gdpr": require("gdpr", "personal_data_identifiers") + require("gdpr", "special_categories"),
        "ccpa": [name for group in require("ccpa", "personal_information") for names in group.values() for name in names],
        "hipaa": require("hipaa", "phi_identifiers"),
        "lgpd": require("lgpd", "personal_data_identifiers") + require("lgpd", "sensitive_personal_data"),
    }
    for regulation, names in lists.items():
        print(f"  {regulation:<6}{len(names)} entries, such as {', '.join(names[:3])}")
    assert len(lists["hipaa"]) == 18, "Safe Harbor has 18 kinds of identifiers"
    common = set(lists["gdpr"]) & set(lists["ccpa"])
    print(f"  In both the GDPR and the CCPA list, word for word: {', '.join(sorted(common))}")
    print("  So a table can pass one check and fail another. Run all that apply.")

    print("\n5. Unknown names and changes")
    assert get_preset_field("gdpr", "consent.metadata_field") is None
    print("  get_preset_field returns None for a misspelled field, so check for it:")
    try:
        require("gdpr", "consent.metadata_field")
    except KeyError as error:
        print(f"    KeyError: {error.args[0]}")
    try:
        load_preset("pipeda")
    except FileNotFoundError as error:
        print(f"  A missing preset is an error:\n    {error}")
    else:
        raise AssertionError("there is a PIPEDA preset now: update this example")

    # Presets are loaded once and shared with check_compliance. Copy one before you change it, or
    # every later check in this process uses your version.
    stricter = copy.deepcopy(load_preset("gdpr"))
    stricter["data_minimization"]["max_recommended_columns"] = 8
    original = get_preset_field("gdpr", "data_minimization.max_recommended_columns")
    print(f"  Limit for columns in our own copy: 8, in the preset: {original}")
    assert original == 20

    print("\nThe presets are short summaries for automatic checks. They are not the text of the laws,")
    print("can be out of date and do not say which law applies to you. Ask a lawyer about that.")


if __name__ == "__main__":
    main()
