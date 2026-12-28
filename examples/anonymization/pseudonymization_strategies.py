"""Pseudonymization with hashes, salted hashes, your own mapping and format options.

Pseudonymization replaces an identifier by a code, and the same identifier always by the same code,
so that the rows of one person can still be counted together. The example compares the strategies,
shows how a plain hash is undone by guessing, and what preserve_format and format_pattern do.

Pseudonymized data is still personal data: whoever has the salt or the mapping can go back.

The strategy "fpe" has its own example, format_preserving_encryption.py.

Run it from any folder:

    python examples/anonymization/pseudonymization_strategies.py
"""

import secrets

import pandas as pd

from secureml import anonymize

VISITS = pd.DataFrame(
    {
        "badge": ["B-0417", "B-2093", "B-0417", "B-7731"],
        "name": ["Ann Bell", "Adam Brown", "Ann Bell", "Carla Diaz"],
        "email": ["ann@example.com", "adam.brown@example.com", "ann@example.com", "carla@example.org"],
        "minutes": [30, 45, 20, 60],
    }
)
IDENTIFIERS = ["badge", "name", "email"]


def pseudonymize(columns=IDENTIFIERS, **options):
    return anonymize(VISITS, method="pseudonymization", sensitive_columns=list(columns), **options)


def show(title, table):
    print(f"\n{title}")
    print(table.to_string(index=False))


def undo_by_guessing(codes, **options):
    """Pseudonymize every possible badge number and look the codes up in the result."""
    guesses = pd.DataFrame({"badge": [f"B-{number:04d}" for number in range(10000)]})
    guessed = anonymize(guesses, method="pseudonymization", sensitive_columns=["badge"], **options)
    table = dict(zip(guessed["badge"], guesses["badge"]))
    return [table.get(code) for code in codes]


def compare_hashes():
    # preserve_format=False gives the plain code for every value
    hashed = pseudonymize(strategy="hash", preserve_format=False)
    show("1. strategy='hash'", hashed)
    # Rows 0 and 2 belong to the same person, and still do
    for column in IDENTIFIERS:
        assert hashed[column][0] == hashed[column][2]
        assert hashed[column].nunique() == VISITS[column].nunique()
    print(f"Minutes per badge: {hashed.groupby('badge', sort=False)['minutes'].sum().tolist()}")

    # The salt has to be random, stay secret, and be stored: a new salt gives new codes
    salt = secrets.token_hex(16)
    salted = pseudonymize(strategy="deterministic", salt=salt, preserve_format=False)
    show("2. strategy='deterministic' with a secret salt", salted)
    assert salted["badge"][0] == salted["badge"][2] != hashed["badge"][0]
    assert salted.equals(pseudonymize(strategy="deterministic", salt=salt, preserve_format=False))

    print("\n3. An attacker who tries all 10000 badge numbers finds")
    from_hash = undo_by_guessing(hashed["badge"], strategy="hash", preserve_format=False)
    from_salted = undo_by_guessing(salted["badge"], strategy="hash", preserve_format=False)
    with_salt = undo_by_guessing(salted["badge"], strategy="deterministic", salt=salt, preserve_format=False)
    print(f"  from the plain hashes:              {from_hash}")
    print(f"  from the salted hashes:             {from_salted}")
    print(f"  from the salted hashes, with salt:  {with_salt}")
    assert from_hash == with_salt == VISITS["badge"].tolist()
    assert from_salted == [None] * len(VISITS)
    print("  Names, phone numbers and e-mail addresses can be guessed the same way: use a secret salt.")


def use_own_mapping():
    # For codes that people have to read or type. The mapping undoes the pseudonyms, so protect it.
    mapping = {"B-0417": "visitor-1", "B-2093": "visitor-2"}
    mapped = pseudonymize(["badge"], strategy="custom", mapping=mapping, preserve_format=False)
    show("4. strategy='custom' with a mapping that lacks B-7731", mapped[["badge", "minutes"]])
    assert mapped["badge"].tolist()[:3] == ["visitor-1", "visitor-2", "visitor-1"]
    # A value without an entry silently gets the plain hash, which can be guessed as shown above
    plain = pseudonymize(["badge"], strategy="hash", preserve_format=False)
    assert mapped["badge"][3] == plain["badge"][3]
    missing = sorted(set(VISITS["badge"]) - set(mapping))
    print(f"Badges that got a plain hash instead: {missing}. Complete the mapping before you use it.")
    assert missing == ["B-7731"]


def keep_the_format():
    salt = secrets.token_hex(16)
    formatted = pseudonymize(strategy="deterministic", salt=salt, preserve_format=True)
    show("5. preserve_format=True (the default)", formatted)
    # Convenient for software that expects an address, but it keeps part of the original
    assert formatted["email"].str.endswith(("@example.com", "@example.org")).all()
    assert formatted["name"][0] == formatted["name"][1] == "A. B."
    print("The e-mail domains and the initials are real, and Ann Bell and Adam Brown became the same person.")
    print(f"The code for ann@ has only {len('ann')} characters, so in a large table different people will share it.")

    # format_pattern: only the matching part is replaced
    by_pattern = pseudonymize(["badge"], strategy="deterministic", salt=salt, format_pattern=r"\d+")
    show(r"6. format_pattern=r'\d+' keeps the 'B-'", by_pattern[["badge", "minutes"]])
    assert by_pattern["badge"].str.fullmatch(r"B-[0-9a-f]{4}").all()
    # Text that does not match is left as it is, so a badge written differently would be published
    unusual = anonymize(
        pd.DataFrame({"badge": ["B-0417", "GUEST"]}),
        method="pseudonymization",
        sensitive_columns=["badge"],
        strategy="deterministic",
        salt=salt,
        format_pattern=r"\d+",
    )
    print(f"A value without digits stays readable: {unusual['badge'][1]}. Check your data against the pattern first.")
    assert unusual["badge"][1] == "GUEST"


def main():
    show("Original visits", VISITS)
    compare_hashes()
    use_own_mapping()
    keep_the_format()
    print("\nRecommendation: 'deterministic' with a random secret salt and preserve_format=False,")
    print("unless other software needs the format.")


if __name__ == "__main__":
    main()
