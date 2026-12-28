"""Attack a table without names, then see how k-anonymity changes the result.

A hospital publishes patient records without names. An attacker has a public register with the
name, birth date, postal code and sex of every resident, and looks for the residents that fit each
record. If only one fits, the attacker knows whose diagnosis it is. The same attack is then run
on k-anonymized versions of the records, and a table compares the risk with the lost detail.

Run it from any folder:

    python examples/anonymization/reidentification_risk.py
"""

import numpy as np
import pandas as pd

from secureml import anonymize

SHARED = ["birth_date", "postal_code", "sex"]
K_VALUES = [2, 5, 30, 100]


def make_town(residents=12000, patients=4000, seed=5):
    """Invent a register of residents, and the records of those who are patients."""
    rng = np.random.default_rng(seed)
    birth = pd.Timestamp("1940-01-01") + pd.to_timedelta(rng.integers(0, 60 * 365, residents), unit="D")
    register = pd.DataFrame(
        {
            "name": [f"Resident {i:05d}" for i in range(residents)],
            "birth_date": birth,
            "postal_code": rng.choice(["99901", "99902", "99903", "99904", "99905"], residents, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
            "sex": rng.choice(["F", "M"], residents),
        }
    )
    # The index is the row in the register. The attacker does not get it: it is only used to grade the attack.
    records = register.sample(patients, random_state=seed).drop(columns="name")
    records["diagnosis"] = rng.choice(["asthma", "diabetes", "migraine", "fracture", "cancer"], patients)
    return register, records


def residents_that_fit(register, released, column, value):
    """Mark the residents who could be behind a value in the released table."""
    if isinstance(value, pd.Timestamp):
        return (register[column] == value).to_numpy()
    if value == "[SUPPRESSED]":
        return np.ones(len(register), dtype=bool)
    if value in ("[GENERALIZED]", "[UNKNOWN]") or value.startswith("GROUP_"):
        # The attacker can tell that it is none of the values that are still visible (for dates: none are)
        return ~register[column].isin(released[column]).to_numpy()
    if column == "birth_date":  # "1975-03", "1975" or "1970s"
        return register[column].dt.strftime("%Y-%m-%d").str.startswith(value[:3] if value.endswith("s") else value).to_numpy()
    return (register[column] == value).to_numpy()


def attack(register, released):
    """Get the number of residents that fit each record, and the name found if there is only one."""
    masks = {
        (column, value): residents_that_fit(register, released, column, value)
        for column in SHARED
        for value in released[column].unique()
    }
    names = register["name"].to_numpy()
    fits, found = {}, {}
    for combination in released[SHARED].drop_duplicates().itertuples(index=False, name=None):
        mask = np.logical_and.reduce([masks[pair] for pair in zip(SHARED, combination)])
        fits[combination] = int(mask.sum())
        found[combination] = names[mask][0] if mask.sum() == 1 else None
    rows = list(released[SHARED].itertuples(index=False, name=None))
    return np.array([fits[row] for row in rows]), [found[row] for row in rows]


def measure(label, register, released):
    candidates, found = attack(register, released)
    truth = register.loc[released.index, "name"]
    correct = sum(guess == name for guess, name in zip(found, truth))
    assert correct == sum(guess is not None for guess in found), "a unique fit must be the right person"
    groups = released.groupby(SHARED)["diagnosis"]
    visible = released[released["sex"] != "[SUPPRESSED]"]
    row = {
        "version": label,
        "named": correct,
        "highest_risk": 1 / candidates.min(),
        "average_risk": (1 / candidates).mean(),
        "same_diagnosis": int((groups.transform("nunique") == 1).sum()),
        "smallest_group": int(groups.size().min()),
        "birth_values": visible["birth_date"].nunique(),
        "postal_values": visible["postal_code"].nunique(),
        "suppressed_%": 100 * released["sex"].eq("[SUPPRESSED]").mean(),
    }
    return row, int(candidates.min())


def main():
    register, records = make_town()
    print(f"Register: {len(register)} residents with names. Published: {len(records)} records without names.")

    raw, _ = measure("raw", register, records)
    print(f"The attacker finds the name behind {raw['named']} of {len(records)} raw records, for example:")
    _, found = attack(register, records.head(2))
    for name, diagnosis in zip(found, records["diagnosis"]):
        print(f"  {name}: {diagnosis}")
    assert raw["named"] > 0.9 * len(records)

    rows = [raw]
    for k in K_VALUES:
        released = anonymize(
            records, method="k-anonymity", k=k, sensitive_columns=["diagnosis"], quasi_identifier_columns=SHARED
        )
        row, fewest = measure(f"k={k}", register, released)
        rows.append(row)
        # All members of a group are in the register, so at least k residents fit each record
        assert row["smallest_group"] >= k
        assert fewest >= k and row["named"] == 0
    table = pd.DataFrame(rows).set_index("version")

    print("\nRisk (the first four columns) and remaining detail (the others):")
    print(table.round(4).to_string())
    print(
        "\n  named            records for which exactly one resident fits"
        "\n  highest_risk     chance to name the easiest record correctly by guessing"
        "\n  same_diagnosis   records in groups where everybody has the same diagnosis"
        "\n  birth_values     distinct birth dates, years or decades that are left"
    )
    assert table["average_risk"].is_monotonic_decreasing
    assert table["birth_values"].is_monotonic_decreasing

    print("\nAny k above 1 stops this attack, and a larger k can cost more detail. But look at same_diagnosis:")
    print("an attacker who knows that somebody is a patient learns the diagnosis from such a group without")
    print("naming a record. Check for it, and remember that an attacker may know more columns than you assumed.")


if __name__ == "__main__":
    main()
