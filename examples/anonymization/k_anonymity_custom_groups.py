"""k-anonymity with your own category groups and tuned settings, on a health survey.

A research team releases survey answers. By default every job stays its own group and only rare
jobs are lumped together, which splits the data into many small groups. The team prefers broader
groups with a meaning, such as "care". This example shows

- quasi_identifier_columns: which columns to protect,
- categorical_generalization_levels: readable groups for categories,
- numeric_generalization_strategy: equal_width or equal_frequency ranges,
- max_generalization_iterations and suppression_threshold: how coarser values are traded for
  fewer suppressed rows.

Run it from any folder:

    python examples/anonymization/k_anonymity_custom_groups.py
"""

from collections import Counter

import numpy as np
import pandas as pd

from secureml import anonymize

K = 5
QUASI_IDENTIFIERS = ["age", "income", "job", "district"]
SENSITIVE = ["condition"]
JOB_GROUPS = {
    "nurse": "care", "doctor": "care", "midwife": "care",
    "teacher": "education", "lecturer": "education",
    "plumber": "trades", "electrician": "trades", "roofer": "trades",
}
DISTRICT_GROUPS = {"Oak Hill": "north", "Pine End": "north", "Harbour": "south", "Mill Bay": "south"}
GROUPS = {"job": JOB_GROUPS, "district": DISTRICT_GROUPS}


def make_survey(n=3000, seed=11):
    """Invent a survey. Incomes are skewed: most are modest, a few are very high."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 70, n),
            "income": rng.lognormal(10.3, 0.6, n).round(-2),
            "job": rng.choice(list(JOB_GROUPS), n, p=[0.3, 0.1, 0.001, 0.25, 0.05, 0.15, 0.147, 0.002]),
            "district": rng.choice(list(DISTRICT_GROUPS), n),
            "condition": rng.choice(["none", "asthma", "diabetes", "migraine"], n, p=[0.6, 0.15, 0.1, 0.15]),
        }
    )


def protect(survey, **settings):
    """Anonymize the survey and check the guarantee without help from the library."""
    options = {"categorical_generalization_levels": GROUPS, **settings}
    released = anonymize(
        survey,
        method="k-anonymity",
        k=K,
        sensitive_columns=SENSITIVE,
        quasi_identifier_columns=QUASI_IDENTIFIERS,
        **options,
    )
    sizes = Counter(map(tuple, released[QUASI_IDENTIFIERS].astype(str).to_numpy()))
    assert min(sizes.values()) >= K, "a group is smaller than k"
    return released


def readable(released):
    """The rows whose quasi-identifiers were not suppressed."""
    return released[released["job"] != "[SUPPRESSED]"]


def lost_share(survey, released):
    """Fraction of the rows whose quasi-identifiers were suppressed or that were removed."""
    return 1 - len(readable(released)) / len(survey)


def main():
    survey = make_survey()

    print("1. Your own groups for categories")
    default = protect(survey, categorical_generalization_levels=None)
    custom = protect(survey)
    print("   default jobs:", sorted(readable(default)["job"].unique()))
    print("   custom jobs: ", sorted(readable(custom)["job"].unique()))
    for name, released in {"default": default, "custom": custom}.items():
        kept = readable(released)
        print(f"   {name}: {kept['age'].nunique()} age and {kept['income'].nunique()} income ranges, "
              f"{lost_share(survey, released):.1%} of rows lost")
    assert set(readable(custom)["job"]) == {"care", "education", "trades"}
    assert lost_share(survey, custom) < lost_share(survey, default)
    # Values without a group are not passed on, they become "[UNKNOWN]"
    incomplete = {**GROUPS, "job": {k: v for k, v in JOB_GROUPS.items() if v != "trades"}}
    partial = protect(survey, categorical_generalization_levels=incomplete)
    print("   without the trades:", sorted(readable(partial)["job"].unique()))
    assert not set(partial["job"]) & set(JOB_GROUPS)

    print("\n2. Ranges for a skewed number (income only, 2 iterations)")
    for strategy in ("equal_width", "equal_frequency"):
        released = anonymize(
            survey, method="k-anonymity", k=K, sensitive_columns=SENSITIVE,
            quasi_identifier_columns=["income"], numeric_generalization_strategy=strategy,
            max_generalization_iterations=2, suppression_threshold=0.0,
        )
        kept = released[released["income"] != "[SUPPRESSED]"]["income"]
        sizes = kept.value_counts()
        print(f"   {strategy}: {len(sizes)} ranges of {sizes.min()} to {sizes.max()} people, "
              f"{1 - len(kept) / len(survey):.1%} of rows lost")
        assert sizes.min() >= K
    print("   Ranges of equal width waste most of their detail on the few high incomes.")

    print("\n3. More iterations: coarser values, fewer lost rows (suppression_threshold=0)")
    print("   iterations  age ranges  income ranges  rows lost")
    losses = []
    for iterations in range(7):
        released = protect(survey, max_generalization_iterations=iterations, suppression_threshold=0.0)
        kept = readable(released)
        print(f"   {iterations:10}  {kept['age'].nunique():10}  {kept['income'].nunique():13}  "
              f"{lost_share(survey, released):9.1%}")
        losses.append(lost_share(survey, released))
    assert losses == sorted(losses, reverse=True), "coarser values should not cost more rows"

    print("\n4. A higher threshold stops earlier and keeps more detail (10 iterations allowed)")
    print("   threshold  age ranges  income ranges  rows lost")
    for threshold in (0.0, 0.02, 0.1, 0.3, 0.6):
        released = protect(survey, max_generalization_iterations=10, suppression_threshold=threshold)
        kept = readable(released)
        lost = lost_share(survey, released)
        print(f"   {threshold:9}  {kept['age'].nunique():10}  {kept['income'].nunique():13}  {lost:9.1%}")
        assert lost <= threshold

    print("\nEvery released row shares its age, income, job and district with at least 4 others, or has")
    print("them suppressed. The condition is released unchanged: if a whole group has the same one,")
    print("k-anonymity does not hide it. Choose settings by what the analysis needs, not only by k.")


if __name__ == "__main__":
    main()
