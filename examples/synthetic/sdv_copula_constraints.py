"""Synthetic hotel bookings that follow the rules of real ones, with method "sdv-copula".

A model learns distributions and correlations, but not rules. Left alone it invents guests who
leave before they arrive, hotels in the wrong town, and rooms that are booked twice on one day.
The example counts these mistakes without and with the three supported constraints:

- fixed_combinations: only combinations of values that occur in the original data
  (so they are real values: do not use this for combinations that could identify a person)
- inequality: one column is never larger than another (equal is allowed)
- unique: no combination of values appears twice

Run it from any folder:

    python examples/synthetic/sdv_copula_constraints.py

SDV does not support Python 3.15 yet; the example ends with a message there.
"""

import sys

import numpy as np
import pandas as pd

from secureml import generate_synthetic_data
from secureml.synthetic import SDV_AVAILABLE

HOTELS = {
    "Harbour Inn": ("Lakeside", "North", 90),
    "Station Hotel": ("Lakeside", "North", 70),
    "Hill Lodge": ("Hilltop", "West", 140),
    "River House": ("Rivertown", "South", 110),
}
CONSTRAINTS = [
    {"type": "fixed_combinations", "column_names": ["hotel", "town", "region"]},
    {"type": "inequality", "low_column": "check_in", "high_column": "check_out"},
    {"type": "unique", "columns": ["hotel", "room", "check_in"]},
]


def make_bookings(n=500, seed=4):
    """Invent bookings that keep all the rules."""
    rng = np.random.default_rng(seed)
    hotel = rng.choice(list(HOTELS), n, p=[0.4, 0.3, 0.2, 0.1])
    check_in = pd.Timestamp("2025-06-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    nights = rng.integers(1, 8, n)
    price = np.array([HOTELS[name][2] for name in hotel])
    bookings = pd.DataFrame({
        "guest_name": [f"Guest {i}" for i in range(n)],
        "hotel": hotel,
        "town": [HOTELS[name][0] for name in hotel],
        "region": [HOTELS[name][1] for name in hotel],
        "room": rng.choice(["R1", "R2", "R3", "R4", "R5"], n),
        "check_in": check_in,
        "check_out": check_in + pd.to_timedelta(nights, unit="D"),
        "total": (price * nights * rng.normal(1, 0.05, n)).round(2),
    })
    return bookings.drop_duplicates(["hotel", "room", "check_in"], ignore_index=True)


def count_mistakes(data, original):
    """Count the rows that break a rule, without help from the library."""
    known = set(original[["hotel", "town", "region"]].itertuples(index=False, name=None))
    places = data[["hotel", "town", "region"]].itertuples(index=False, name=None)
    return {
        "hotel in the wrong place": sum(place not in known for place in places),
        "leaves before arrival": int((data["check_out"] < data["check_in"]).sum()),
        "room booked twice": int(data.duplicated(["hotel", "room", "check_in"]).sum()),
    }


def main():
    if not SDV_AVAILABLE:
        print("This example needs SDV, which is not installed (SDV has no Python 3.15 version yet).")
        sys.exit(0)

    bookings = make_bookings()
    options = {
        "num_samples": 400,
        "method": "sdv-copula",
        "sensitive_columns": ["guest_name"],  # replaced by invented names
        "seed": 4,
    }
    free = generate_synthetic_data(bookings, **options)
    constrained = generate_synthetic_data(bookings, constraints=CONSTRAINTS, **options)

    mistakes = pd.DataFrame({
        "original": count_mistakes(bookings, bookings),
        "without constraints": count_mistakes(free, bookings),
        "with constraints": count_mistakes(constrained, bookings),
    })
    print(f"Rows: original {len(bookings)}, without constraints {len(free)}, with {len(constrained)}")
    print("\nRows that break a rule:")
    print(mistakes.to_string())

    print("\nFirst rows without constraints:")
    print(free.head(4).to_string(index=False))
    print("\nFirst rows with constraints:")
    print(constrained.head(4).to_string(index=False))

    nights = {name: (data["check_out"] - data["check_in"]).dt.days.mean()
              for name, data in (("original", bookings), ("with constraints", constrained))}
    print("\nAverage nights: " + ", ".join(f"{name} {value:.1f}" for name, value in nights.items()))

    assert len(constrained) == 400
    assert (mistakes["original"] == 0).all()
    assert (mistakes["without constraints"] > 0).all(), "the comparison would show nothing"
    assert (mistakes["with constraints"] == 0).all()
    assert not set(constrained["guest_name"]) & set(bookings["guest_name"])


if __name__ == "__main__":
    main()
