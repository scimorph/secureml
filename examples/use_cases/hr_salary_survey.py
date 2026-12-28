"""Release the answers of an internal salary survey so that they stay useful.

A company asked its employees for their salary and satisfaction and promised that nobody would
be recognizable. The works council wants the rows, not only averages, to study pay gaps itself.

1. leave out names and shorten the long tail of very high salaries
2. put ages and years of service into bands that make sense to the readers
3. apply k-anonymity to the columns that colleagues know about each other
4. check the release, and compare its statistics with the original answers

Run it from any folder:

    python examples/use_cases/hr_salary_survey.py
"""

import numpy as np
import pandas as pd

from secureml import anonymize

K = 8
KNOWN_TO_COLLEAGUES = ["department", "level", "gender", "age", "years_of_service"]
ANSWERS = ["salary", "satisfaction"]
SUPPRESSED = "[SUPPRESSED]"
LEVEL_PAY = {"junior": 42000, "senior": 60000, "lead": 78000}


def make_survey(n=3000, seed=3):
    """Invent the answers, with a pay gap of 5% between women and men of the same level."""
    rng = np.random.default_rng(seed)
    level = rng.choice(list(LEVEL_PAY), n, p=[0.5, 0.35, 0.15])
    gender = rng.choice(["woman", "man"], n)
    age = np.clip(rng.normal([{"junior": 32, "senior": 42, "lead": 48}[x] for x in level], 7), 20, 66).astype(int)
    pay = np.array([LEVEL_PAY[x] for x in level]) * rng.normal(1, 0.08, n) * np.where(gender == "woman", 0.95, 1)
    survey = pd.DataFrame(
        {
            "name": [f"Employee {i:04d}" for i in range(n)],
            "department": rng.choice(["Sales", "Engineering", "Support", "Legal"], n, p=[0.35, 0.4, 0.248, 0.002]),
            "level": level,
            "gender": gender,
            "age": age,
            "years_of_service": np.minimum(rng.integers(0, 30, n), age - 19),
            "salary": pay.round(),
            "satisfaction": rng.integers(1, 6, n),
        }
    )
    survey.loc[0, ["level", "salary"]] = ["lead", 410000]  # One director earns far more than anyone else
    return survey


def prepare_release(survey):
    table = survey.drop(columns="name")

    # k-anonymity does not change the answers. A salary that is unique and widely known would
    # identify a person all by itself, so cap the highest 1% and round the rest.
    cap = table["salary"].quantile(0.99)
    table["salary"] = table["salary"].clip(upper=cap).round(-3)

    # Bands chosen for the readers. Left to itself, k-anonymity would pick odd limits such as 38.4.
    table = anonymize(
        table,
        method="generalization",
        sensitive_columns=["age", "years_of_service"],
        generalization_rules={
            "age": {"method": "range", "range_size": 20, "min_bound": 20},
            "years_of_service": {"method": "range", "range_size": 15, "min_bound": 0},
        },
    )
    released = anonymize(
        table,
        method="k-anonymity",
        k=K,
        sensitive_columns=ANSWERS,
        quasi_identifier_columns=KNOWN_TO_COLLEAGUES,
        suppression_threshold=0.1,
    )
    # The order of the rows and the index would lead back to the original table. Shuffle without a
    # fixed seed: whoever knows the seed can undo the shuffle.
    return released.sample(frac=1).reset_index(drop=True)


def check_release(survey, released):
    groups = released.groupby(KNOWN_TO_COLLEAGUES)
    sizes = groups.size()
    suppressed = int(released["department"].eq(SUPPRESSED).sum())
    print(f"Rows: {len(survey)} -> {len(released)}, of which {suppressed} without background data")
    print(f"Groups: {len(sizes)}, the smallest has {sizes.min()} people (k = {K})")
    print(f"Highest salary: {survey['salary'].max():.0f} -> {released['salary'].max():.0f}")
    # If all members of a group gave the same answer, the group would reveal it
    fewest_answers = int(groups["satisfaction"].nunique().min())
    print(f"Every group has at least {fewest_answers} different satisfaction scores")

    assert sizes.min() >= K
    assert len(survey) - len(released) < K
    assert "name" not in released
    assert released["salary"].max() < survey["salary"].max()
    assert fewest_answers > 1
    assert not released["department"].eq("Legal").any(), "the tiny department must not be visible"


def pay_gap(table):
    """How much less women earn than men of the same level, in percent of the median."""
    medians = table.groupby(["level", "gender"])["salary"].median().unstack()
    return (100 * (1 - medians["woman"] / medians["man"])).round(1)


def compare_statistics(survey, released):
    usable = released[released["department"] != SUPPRESSED]
    comparison = pd.DataFrame(
        {
            "median_original": survey.groupby("level")["salary"].median(),
            "median_released": usable.groupby("level")["salary"].median(),
            "gap_%_original": pay_gap(survey),
            "gap_%_released": pay_gap(usable),
        }
    )
    print("\nMedian salary and pay gap per level:")
    print(comparison.round(1).to_string())
    print("\nMedian salary per department in the release (with the number of answers):")
    print(usable.groupby("department")["salary"].agg(["median", "size"]).to_string())

    error = (comparison["median_released"] / comparison["median_original"] - 1).abs().max()
    print(f"\nThe medians differ by at most {100 * error:.1f}%")
    assert error < 0.03
    assert (comparison["gap_%_released"] - comparison["gap_%_original"]).abs().max() < 3


def main():
    survey = make_survey()
    released = prepare_release(survey)
    print("Released rows:")
    print(released.head(5).to_string(), "\n")
    check_release(survey, released)
    compare_statistics(survey, released)
    print("\nWhat remains: someone who knows a colleague's background still learns the range of salaries")
    print("in the colleague's group. Agree on the use of the table with its readers, and do not publish a")
    print("second version of the same survey: comparing two versions can undo the protection.")


if __name__ == "__main__":
    main()
