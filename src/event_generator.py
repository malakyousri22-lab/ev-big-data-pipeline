"""Simulated live source: emits new 'EV registration' events as JSON files.

Samples real rows from the cleaned dataset (so the stream follows the real
distribution), stamps them with the current time and writes one small JSON-lines
file per batch into the streaming input folder.

Usage: python event_generator.py [--batches 30] [--per-batch 50] [--sleep 2]
"""
import argparse
import json
import os
import random
import time
import uuid
from datetime import datetime

import config


def load_pool():
    import pandas as pd

    df = pd.read_parquet(
        config.CLEAN,
        columns=["make", "model", "model_year", "ev_type_short", "county", "city", "lat", "lon", "range_known"],
    ).dropna(subset=["make", "model", "county"])
    return df.to_dict("records")


def clean(v):
    return None if v != v else v  # NaN -> None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--per-batch", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=2.0)
    args = ap.parse_args()

    pool = load_pool()
    os.makedirs(config.STREAM_IN, exist_ok=True)
    print(f"pool={len(pool)} rows -> writing to {config.STREAM_IN}")

    for b in range(args.batches):
        rows = []
        for r in random.sample(pool, args.per_batch):
            rows.append(
                {
                    "event_id": str(uuid.uuid4()),
                    "event_time": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                    "make": r["make"],
                    "model": r["model"],
                    "model_year": int(r["model_year"]),
                    "ev_type_short": r["ev_type_short"],
                    "county": r["county"],
                    "city": r["city"],
                    "lat": clean(r["lat"]),
                    "lon": clean(r["lon"]),
                }
            )
        tmp = os.path.join(config.STREAM_IN, f".tmp_{b}.json")
        final = os.path.join(config.STREAM_IN, f"events_{int(time.time()*1000)}_{b}.json")
        with open(tmp, "w") as f:
            f.write("\n".join(json.dumps(x) for x in rows))
        os.rename(tmp, final)  # atomic: Spark never sees half-written files
        print(f"batch {b+1}/{args.batches}: {len(rows)} events")
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
