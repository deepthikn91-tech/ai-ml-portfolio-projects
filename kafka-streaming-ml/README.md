# Kafka Streaming ML Inference Pipeline

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepthikn91-tech/ai-ml-portfolio-projects/blob/main/kafka-streaming-ml/run_in_colab.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/deepthikn91-tech/ai-ml-portfolio-projects)

Codespaces opens the whole repo - cd into this folder and follow the Run steps below.

A personal portfolio project (built December 2026) demonstrating a real-time
ML inference pipeline: events stream through Apache Kafka, a scikit-learn
model scores each event as it arrives, and a monitoring layer watches the
live stream for drift and performance decay.

## What it does

1. **`generate_sample_data.py`** — Creates 500 synthetic transactions with a
   learnable risk pattern (features: amount, hour, distance from home,
   merchant code; binary label).
2. **`producer.py`** — Publishes the transactions as JSON events to the
   `transactions` Kafka topic (kafka-python, keyed by event_id, `acks=all`).
3. **`consumer_inference.py`** — Trains a RandomForest model on the
   historical data (offline step), then consumes the topic in a consumer
   group, scores each event, and appends predictions to `predictions.jsonl`.
   Offsets are committed manually only after a successful write
   (at-least-once processing).
4. **`monitoring.py`** — Rolling-window monitoring over the stream:
   Population Stability Index (PSI) drift check on the score distribution
   plus rolling positive rate and accuracy when labels are available.

## Architecture

```
sample CSV ──> producer.py ──> Kafka topic "transactions"
                                    │  (docker-compose broker)
                                    v
                          consumer_inference.py
                            ├─ RandomForest scoring per event
                            ├─ predictions.jsonl (results sink)
                            └─ StreamMonitor ──> PSI drift + rolling accuracy
```

## How to run

```bash
pip install -r requirements.txt
docker compose up -d                    # local Kafka + Zookeeper
python generate_sample_data.py          # creates sample_transactions.csv
python producer.py                      # publishes the event stream
python consumer_inference.py --max-events 100   # scores events live
docker compose down
```

## Interview walkthrough

- **Why Kafka between the producer and the model?** The broker decouples
  event production from inference: it buffers bursts, replays history, and
  lets multiple consumer groups read the same stream (scoring, monitoring,
  warehousing) independently. Direct API calls would couple uptime and lose
  events whenever the model service is down.
- **Delivery semantics:** The consumer disables auto-commit and commits
  offsets only after the prediction is written — at-least-once delivery. A
  crash can reprocess an event but never silently drop one; downstream
  writes are keyed by `event_id` so duplicates are detectable.
- **Consumer groups and partitions:** Events are keyed by `event_id`, so
  all events for one transaction hash to the same partition and stay
  ordered per key. Scaling out means adding consumer instances to the group
  (up to the partition count).
- **Offline training, online serving:** The model is trained in batch on
  historical data and loaded by the consumer for per-event scoring — the
  standard pattern; the training/serving feature code paths must stay
  identical to avoid training-serving skew.
- **Monitoring:** Accuracy alone is a lagging indicator (labels arrive
  late), so the monitor also tracks *prediction drift* with PSI between the
  reference score distribution and the live window: <0.1 stable, 0.1–0.25
  moderate shift, >0.25 significant drift — the trigger to investigate data
  changes and schedule retraining. This mirrors what tools like Evidently
  or Arize compute in production.

## Skills demonstrated

Apache Kafka (producers, consumers, consumer groups, offsets), real-time /
streaming ML inference, scikit-learn, model monitoring, drift detection
(PSI), Docker / docker-compose, Python.
