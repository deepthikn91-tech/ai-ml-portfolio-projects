"""
generate_sample_data.py -- Synthetic transaction stream generator.

Creates a small CSV of fake payment-like transactions with features a fraud /
risk model would use (amount, hour of day, distance from home, merchant
category code) plus a binary label. The data is generated with a deliberate
signal (large amounts at odd hours far from home are likelier to be labelled
positive) so the scikit-learn model in consumer_inference.py has something
real to learn. Used both to pre-train the demo model and as the producer's
event source.

Usage:
    python generate_sample_data.py            # writes sample_transactions.csv
"""

import csv
import random
from pathlib import Path

random.seed(42)
OUT = Path(__file__).parent / "sample_transactions.csv"
N_ROWS = 500


def make_row(i: int) -> dict:
    amount = round(random.lognormvariate(3.5, 1.0), 2)      # skewed, mostly small
    hour = random.randint(0, 23)
    distance_km = round(random.expovariate(1 / 8.0), 2)      # mostly near home
    merchant = random.choice([5411, 5812, 4900, 5999, 6011])  # MCC codes
    # Ground-truth rule with noise: risky pattern -> higher positive chance.
    risky = (amount > 300 and hour in (1, 2, 3, 4)) or distance_km > 60
    label = 1 if (risky and random.random() < 0.8) or random.random() < 0.02 else 0
    return {
        "event_id": f"evt-{i:05d}",
        "amount": amount,
        "hour": hour,
        "distance_km": distance_km,
        "merchant_code": merchant,
        "label": label,
    }


def main() -> None:
    rows = [make_row(i) for i in range(N_ROWS)]
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    positives = sum(r["label"] for r in rows)
    print(f"Wrote {len(rows)} rows ({positives} positive) to {OUT}")


if __name__ == "__main__":
    main()
