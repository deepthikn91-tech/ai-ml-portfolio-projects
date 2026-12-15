"""
producer.py -- Kafka producer for the streaming ML demo.

Reads transactions from sample_transactions.csv and publishes them as JSON
events to the `transactions` Kafka topic, keyed by event_id so all events for
one transaction land on the same partition (ordering per key). delivery
callbacks report broker acknowledgements; flush() on exit guarantees nothing
is left in the client buffer.

Start the broker first:  docker compose up -d
Usage:                   python producer.py [--delay 0.2]
"""

import argparse
import csv
import json
import time
from pathlib import Path

from kafka import KafkaProducer

DATA_PATH = Path(__file__).parent / "sample_transactions.csv"
TOPIC = "transactions"


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish transactions to Kafka.")
    parser.add_argument("--delay", type=float, default=0.2,
                        help="Seconds between events (simulates a live stream).")
    parser.add_argument("--bootstrap", default="localhost:9092")
    args = parser.parse_args()

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8"),
        acks="all",  # wait for the leader + replicas to acknowledge
    )

    with DATA_PATH.open() as f:
        for row in csv.DictReader(f):
            event = {
                "event_id": row["event_id"],
                "amount": float(row["amount"]),
                "hour": int(row["hour"]),
                "distance_km": float(row["distance_km"]),
                "merchant_code": int(row["merchant_code"]),
                "label": int(row["label"]),
            }
            producer.send(TOPIC, key=event["event_id"], value=event)
            print(f"-> {event['event_id']} amount={event['amount']}")
            time.sleep(args.delay)

    producer.flush()
    producer.close()
    print("All events published.")


if __name__ == "__main__":
    main()
