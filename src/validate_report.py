"""Final pipeline step: validate outputs of every stage and write a summary report."""
import json
import os
import sys

import config


def main():
    spark = config.get_spark("EV-Report")
    spark.sparkContext.setLogLevel("WARN")

    counts = {
        "clean_rows": spark.read.parquet(config.CLEAN).count(),
        "stream_scored_events": spark.read.parquet(f"{config.STREAM_OUT}/scored_events").count(),
        "stream_windows": spark.read.parquet(f"{config.STREAM_OUT}/windowed").count(),
    }
    print(counts)

    problems = [k for k, v in counts.items() if v == 0]
    os.makedirs(config.REPORT, exist_ok=True)
    metrics_path = os.path.join(config.REPORT, "ml_metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    with open(os.path.join(config.REPORT, "pipeline_report.json"), "w") as f:
        json.dump({"counts": counts, "ml": metrics, "problems": problems}, f, indent=2)

    spark.stop()
    if problems:
        print("VALIDATION FAILED:", problems)
        sys.exit(1)
    print("VALIDATION OK")


if __name__ == "__main__":
    main()
