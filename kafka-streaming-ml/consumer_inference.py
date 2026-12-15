"""
consumer_inference.py -- Streaming inference consumer.

Trains a small scikit-learn classifier on the historical sample data, then
consumes the `transactions` topic from Kafka and scores every event in near
real time, writing each prediction (event, score, decision, true label when
present) as a JSON line to predictions.jsonl. A monitoring hook
(monitoring.StreamMonitor) is updated per event so drift/performance checks
run on the same stream.

Key streaming concepts shown:
  * consumer group (`group_id`) -- Kafka tracks offsets per group, so the
    consumer can restart and resume where it stopped;
  * manual offset commits after processing -- at-least-once delivery: an
    event is never lost, it may be processed twice after a crash;
  * online scoring with a model trained offline (the classic lambda-style
    split: batch training, streaming serving).

Usage:  python consumer_inference.py [--max-events 100]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from kafka import KafkaConsumer
from sklearn.ensemble import RandomForestClassifier

from monitoring import StreamMonitor

DATA_PATH = Path(__file__).parent / "sample_transactions.csv"
OUT_PATH = Path(__file__).parent / "predictions.jsonl"
TOPIC = "transactions"
FEATURES = ["amount", "hour", "distance_km", "merchant_code"]
THRESHOLD = 0.5


def train_model() -> RandomForestClassifier:
    """Train the demo model on the historical CSV (offline training step)."""
    rows = list(csv.DictReader(DATA_PATH.open()))
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Consume + score transactions.")
    parser.add_argument("--max-events", type=int, default=0,
                        help="Stop after N events (0 = run until interrupted).")
    parser.add_argument("--bootstrap", default="localhost:9092")
    args = parser.parse_args()

    model = train_model()
    monitor = StreamMonitor(reference_positive_rate=0.05)

    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=args.bootstrap,
        group_id="ml-inference-group",
        auto_offset_reset="earliest",
        enable_auto_commit=False,  # commit manually after successful scoring
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
    )

    processed = 0
    with OUT_PATH.open("a") as out:
        for message in consumer:
            event = message.value
            features = np.array([[event[f] for f in FEATURES]])
            score = float(model.predict_proba(features)[0, 1])
            decision = int(score >= THRESHOLD)

            record = {**event, "score": round(score, 4), "prediction": decision}
            out.write(json.dumps(record) + "\n")
            out.flush()

            monitor.update(score=score, prediction=decision,
                           label=event.get("label"))
            consumer.commit()  # offset advances only after the write succeeds

            processed += 1
            print(f"<- {event['event_id']} score={score:.3f} pred={decision}")
            if args.max_events and processed >= args.max_events:
                break

    consumer.close()
    print(f"Processed {processed} events. Predictions in {OUT_PATH}")
    print("Monitor summary:", monitor.summary())


if __name__ == "__main__":
    main()
