"""Make every kind of column coarser with method="generalization".

A clinic network wants to give a table of visits to its planning team. Exact ages, addresses
and dates are not needed there, and each of them helps to recognize a patient. Every column
gets a rule of its own:

  range      numbers      -> "[30-40)"          topk     keep the k most frequent values
  binning    numbers      -> named groups       concept  lists of values -> group
  rounding   numbers      -> nearest 100        date     day -> month, quarter, year
  hierarchy  town -> region -> country          string   keep the first or last characters

The rules only do what they say. Nothing checks how many people still share a combination of
values, so the script checks that itself at the end.

Run:  python examples/anonymization/generalization_methods.py
No optional extras are needed.
"""

import numpy as np
import pandas as pd

from secureml import anonymize

# Each entry leads one level up: town -> region -> country
PLACES = {
    "Ashford": "Northland", "Brookton": "Northland", "Cresthill": "Southland",
    "Dunmore": "Southland", "Northland": "Examplia", "Southland": "Examplia",
}
CONCEPTS = {
    "heart": ["angina", "arrhythmia"],
    "lungs": ["asthma", "bronchitis"],
}


def make_visits(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    return pd.DataFrame(
        {
            "age": rng.normal(50, 18, n).clip(0, 103).round().astype(int),
            "waiting_minutes": rng.exponential(25, n).round(1),
            "cost": rng.lognormal(6, 0.7, n).round(2),
            "town": rng.choice(["Ashford", "Brookton", "Cresthill", "Dunmore"], n),
            "language": rng.choice(
                ["English", "Spanish", "Polish", "Welsh", "Icelandic"], n, p=[0.6, 0.25, 0.1, 0.04, 0.01]
            ),
            "diagnosis": rng.choice(["angina", "arrhythmia", "asthma", "bronchitis", "gout"], n),
            "visit": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), "D"),
            "postcode": [f"{area}{rest:03d}" for area, rest in
                         zip(rng.integers(10, 14, n), rng.integers(0, 1000, n))],
        }
    )


def generalize(data: pd.DataFrame, rules: dict, **options) -> pd.DataFrame:
    """Only the listed columns are changed, all others are returned as they are."""
    return anonymize(
        data, method="generalization", sensitive_columns=list(rules), generalization_rules=rules, **options
    )


def compare(visits: pd.DataFrame, column: str, rules: dict[str, dict], **options) -> dict[str, pd.Series]:
    """Apply several rules to one column and print the first values next to each other."""
    results = {name: generalize(visits, {column: rule}, **options)[column] for name, rule in rules.items()}
    print(f"\n{column}")
    for name, values in {"original": visits[column], **results}.items():
        sample = "  ".join(f"{str(value).removesuffix(' 00:00:00'):<13}" for value in values.head(4))
        print(f"  {name:<24}{sample} {values.nunique():>4} different values")
    return results


def main() -> None:
    visits = make_visits()

    # range and binning: numbers become text
    # There is no top group of its own for range, so limit rare high ages first: few people
    # are over 90, and an exact range such as [100-110) would point to one of them.
    visits["age"] = visits["age"].clip(upper=90)
    ages = compare(visits, "age", {
        "range": {"method": "range", "range_size": 10},
        "range, start at 18": {"method": "range", "range_size": 20, "min_bound": 18, "include_bounds": False},
    })
    assert set(ages["range"]) == {f"[{low}-{low + 10})" for low in range(0, 100, 10)}

    # Without labels, bins are named after the exact smallest and largest value in the data
    names = ["short", "medium", "long"]
    waiting = compare(visits, "waiting_minutes", {
        f"binning, {strategy}": {"method": "binning", "num_bins": 3, "strategy": strategy, "labels": names}
        for strategy in ["equal_width", "quantile", "kmeans"]
    })
    for name, values in waiting.items():
        print(f"    {name:<22}rows per group: {values.value_counts().reindex(names).to_dict()}")
    assert waiting["binning, quantile"].value_counts().min() > 0.3 * len(visits)
    assert waiting["binning, equal_width"].value_counts().min() < 0.1 * len(visits)

    # rounding: numbers stay numbers, so sums and averages still work
    costs = compare(visits, "cost", {
        "rounding, nearest": {"method": "rounding", "base": 100},
        "rounding, floor": {"method": "rounding", "base": 100, "rounding_method": "floor"},
        "rounding, ceiling": {"method": "rounding", "base": 100, "rounding_method": "ceiling"},
    })
    means = {name: values.mean() for name, values in costs.items()}
    print(f"    average: original {visits['cost'].mean():.0f}, "
          f"nearest {means['rounding, nearest']:.0f}, floor {means['rounding, floor']:.0f}, "
          f"ceiling {means['rounding, ceiling']:.0f}")
    assert abs(means["rounding, nearest"] - visits["cost"].mean()) < 10
    assert (costs["rounding, nearest"] % 100 == 0).all()
    assert (costs["rounding, floor"] <= visits["cost"]).all()
    assert (costs["rounding, ceiling"] >= visits["cost"]).all()

    # hierarchy: go up as many levels as you want. The taxonomy can be shared by several rules.
    towns = compare(visits, "town", {
        "hierarchy, level 1": {"method": "hierarchy", "taxonomy_name": "places", "level": 1},
        "hierarchy, level 2": {"method": "hierarchy", "taxonomy_name": "places", "level": 2},
    }, hierarchical_taxonomies={"places": PLACES})
    assert set(towns["hierarchy, level 1"]) == {"Northland", "Southland"}
    assert set(towns["hierarchy, level 2"]) == {"Examplia"}

    # topk: rare values stand out most. min_frequency also drops one of the top k if it is rare.
    languages = compare(visits, "language", {
        "topk, k=2": {"method": "topk", "k": 2},
        "topk, at least 8%": {"method": "topk", "k": 5, "min_frequency": 0.08},
    })
    assert set(languages["topk, k=2"]) == {"English", "Spanish", "Other"}
    assert "Icelandic" not in set(languages["topk, at least 8%"])

    # concept: one list per group. Values that are in no list get default_concept.
    groups = compare(visits, "diagnosis", {
        "concept": {"method": "concept", "concepts": CONCEPTS, "default_concept": "other"},
    })["concept"]
    assert (groups[visits["diagnosis"] == "gout"] == "other").all()

    # date: needs real dates. Dates from a CSV file are text; convert them with pd.to_datetime.
    dates = compare(visits, "visit", {
        level: {"method": "date", "level": level} for level in ["week", "month", "quarter", "year"]
    })
    assert dates["quarter"].nunique() == 4 and dates["month"].nunique() == 12

    # string: values that are not longer than what is kept come back complete
    codes = compare(visits, "postcode", {
        "string, prefix": {"method": "string", "length": 2, "replacement": "***"},
        "string, suffix": {"method": "string", "string_method": "suffix", "length": 1},
        "string, redact": {"method": "string", "string_method": "redact", "length": 1},
    })
    assert codes["string, prefix"].str.fullmatch(r"1[0-3]\*\*\*").all()

    print("\nAll rules together, and how many patients share the same values")
    combinations = ["age", "town", "language", "visit", "postcode"]
    rules = {
        "age": {"method": "range", "range_size": 10},
        "town": {"method": "hierarchy", "taxonomy": PLACES},
        "language": {"method": "topk", "k": 2},
        "visit": {"method": "date", "level": "quarter"},
        "postcode": {"method": "string", "length": 2, "replacement": "***"},
    }
    coarser = {**rules, "age": {"method": "range", "range_size": 50}, "visit": {"method": "date", "level": "year"}}
    alone = {}
    for name, table in {
        "original": visits,
        "rules above": generalize(visits, rules),
        "coarser age and date": generalize(visits, coarser),
    }.items():
        sizes = table.groupby(combinations)["cost"].transform("size")
        alone[name] = (sizes == 1).mean()
        print(f"  {name:<22}{alone[name]:>4.0%} of the patients are the only one with their combination")
    assert alone["original"] > 0.99 and alone["rules above"] > 0.1
    assert alone["coarser age and date"] < 0.05

    print(
        "\nEven sensible rules leave people unique when several columns are combined. If you need a"
        "\nminimum group size, use method=\"k-anonymity\", which measures the groups and hides the rest."
    )


if __name__ == "__main__":
    main()
