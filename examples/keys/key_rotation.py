"""
Rotate the key behind pseudonyms and see which records can still be linked.

A chain of gyms sends visit data to a research partner every quarter. Member numbers are
replaced with strategy="fpe", which keeps them 9 digits long. The same key gives the same
pseudonym, so the partner can follow a member over time. For the third quarter the chain
starts to use a new key. The example measures what that changes, and what it does not:

* new releases no longer match the old ones by pseudonym
* the owner can bring old data to the new key, but only from the original numbers
* someone who has the old key can still undo the old releases
* birth date and postcode still link old and new releases

Pseudonymized data remains personal data, with any key.

Run it with:

    python examples/keys/key_rotation.py

No optional extras are needed.
"""

import os
import secrets
from unittest import mock

import numpy as np
import pandas as pd

from secureml import anonymize

MEMBERS = 300
POSSIBLE_NUMBERS = np.arange(100_000_000, 100_020_000)  # the chain numbers its members in order
# Give each key its own name instead of overwriting the old one, so that it stays clear
# which key belongs to which release, and old data can still be processed.
OLD_KEY = "gym_pseudonyms_v1"
NEW_KEY = "gym_pseudonyms_v2"


def create_key(name: str) -> None:
    """Put a new random key where SecureML looks for it. Real keys belong in a secret store."""
    os.environ[f"SECUREML_{name.upper()}"] = secrets.token_hex(32)


def make_members(rng: np.random.Generator) -> pd.DataFrame:
    """Invent the member list."""
    numbers = rng.choice(POSSIBLE_NUMBERS, MEMBERS, replace=False)
    birth_dates = pd.Timestamp("1950-01-01") + pd.to_timedelta(rng.integers(0, 20_000, MEMBERS), "D")
    return pd.DataFrame(
        {
            "member": numbers.astype(str),
            "birth_date": birth_dates.strftime("%Y-%m-%d"),
            "postcode": rng.choice(["1000", "2000", "3000"], MEMBERS),
        }
    )


def make_quarter(members: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Invent the number of visits of every member in one quarter, in random order."""
    quarter = members.assign(visits=rng.poisson(20, len(members)))
    return quarter.sample(frac=1, random_state=int(rng.integers(1000))).reset_index(drop=True)


def pseudonymize(data: pd.DataFrame, key_name: str) -> pd.DataFrame:
    return anonymize(
        data,
        method="pseudonymization",
        strategy="fpe",
        sensitive_columns=["member"],
        master_key_name=key_name,
    )


def linked_share(left: pd.DataFrame, right: pd.DataFrame, columns: list) -> float:
    """Share of the left rows that match exactly one right row on the given columns."""
    matches = left[columns].merge(right[columns].value_counts().reset_index(), on=columns)
    return float((matches["count"] == 1).sum() / len(left))


def run() -> None:
    rng = np.random.default_rng(12)
    members = make_members(rng)
    q1, q2, q3 = (make_quarter(members, rng) for _ in range(3))

    create_key(OLD_KEY)
    release_1 = pseudonymize(q1, OLD_KEY)
    release_2 = pseudonymize(q2, OLD_KEY)
    # Two numbers can get the same pseudonym: "fpe" cannot be decrypted and is not strictly
    # one-to-one. That is rare with 9 digits, but common with short numbers. Check it.
    assert release_1["member"].is_unique
    assert release_1["member"].str.fullmatch(r"\d{9}").all()
    assert not release_1["member"].isin(members["member"]).any()

    create_key(NEW_KEY)
    release_3 = pseudonymize(q3, NEW_KEY)

    print("1. Members that can be followed by their pseudonym")
    same_key = linked_share(release_1, release_2, ["member"])
    rotated = linked_share(release_1, release_3, ["member"])
    print(f"  quarter 1 and 2, same key:       {same_key:.0%}")
    print(f"  quarter 1 and 3, key was rotated: {rotated:.0%}")
    assert same_key == 1 and rotated == 0

    print("\n2. Bringing quarter 1 to the new key")
    from_original = linked_share(pseudonymize(q1, NEW_KEY), release_3, ["member"])
    from_release = linked_share(pseudonymize(release_1, NEW_KEY), release_3, ["member"])
    print(f"  from the original data:       {from_original:.0%} match quarter 3")
    print(f"  from the pseudonymized file:  {from_release:.0%} match quarter 3")
    print("  So the owner has to keep the original numbers to restore the link. Sending the")
    print("  partner the new version of quarter 1 also undoes the separation: its rows can be")
    print("  matched with the old version, which gives a table of old and new pseudonyms.")
    assert from_original == 1 and from_release == 0

    print("\n3. The old key leaks")
    # Member numbers are easy to guess. With the key, an attacker computes the pseudonym of
    # every possible number and looks it up in the release. No member list is needed.
    guesses = pd.DataFrame({"member": POSSIBLE_NUMBERS.astype(str)})
    lookup = dict(zip(pseudonymize(guesses, OLD_KEY)["member"], guesses["member"]))
    known_1 = (release_1["member"].map(lookup) == q1["member"]).mean()
    known_3 = (release_3["member"].map(lookup) == q3["member"]).mean()
    print(f"  member numbers found in quarter 1: {known_1:.0%}")
    print(f"  member numbers found in quarter 3: {known_3:.0%}")
    print("  Rotation limits the damage to the old releases. It cannot repair those.")
    assert known_1 > 0.99 and known_3 == 0

    print("\n4. Linking without pseudonyms")
    by_details = linked_share(release_1, release_3, ["birth_date", "postcode"])
    print(f"  quarter 1 and 3 by birth date and postcode: {by_details:.0%}")
    assert by_details > 0.9
    # Rotation is only useful if the other columns do not identify people either
    coarse_1, coarse_3 = (
        release.assign(birth_date=release["birth_date"].str[:3] + "0s")
        for release in (release_1, release_3)
    )
    by_decade = linked_share(coarse_1, coarse_3, ["birth_date", "postcode"])
    print(f"  the same with the decade of birth only:     {by_decade:.0%}")
    assert by_decade < 0.05


def main() -> None:
    # Restore the environment afterwards, and ignore SecureML settings of this machine
    with mock.patch.dict(os.environ):
        for name in [name for name in os.environ if name.startswith("SECUREML_")]:
            del os.environ[name]
        run()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
