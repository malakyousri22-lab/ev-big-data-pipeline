"""Task 2 - Spark Structured Streaming.

Reads JSON events from the stream folder, enriches each event with the Spark ML
model trained in the batch stage (predicted electric range), and produces
real-time windowed aggregates (registrations per make / EV type per 30s window).

Runs until --timeout seconds pass with the generator done (so Airflow can finish it).
"""
import argparse

import config
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

SCHEMA = StructType(
    [
        StructField("event_id", StringType()),
        StructField("event_time", StringType()),
        StructField("make", StringType()),
        StructField("model", StringType()),
        StructField("model_year", IntegerType()),
        StructField("ev_type_short", StringType()),
        StructField("county", StringType()),
        StructField("city", StringType()),
        StructField("lat", DoubleType()),
        StructField("lon", DoubleType()),
    ]
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=120, help="seconds to run before stopping")
    args = ap.parse_args()

    spark = config.get_spark("EV-Streaming")
    spark.sparkContext.setLogLevel("WARN")

    model = PipelineModel.load(config.MODEL)

    events = (
        spark.readStream.schema(SCHEMA)
        .option("maxFilesPerTrigger", 2)
        .json(config.STREAM_IN)
        .withColumn("event_ts", F.to_timestamp("event_time"))
        .withWatermark("event_ts", "5 seconds")
    )

    # ML scoring on the live stream
    scored = model.transform(events).withColumn("predicted_range", F.round("prediction", 1))

    # 1) windowed aggregates (written to parquet, one row per window/make/type)
    agg = (
        scored.groupBy(F.window("event_ts", "30 seconds"), "make", "ev_type_short")
        .agg(F.count("*").alias("registrations"), F.round(F.avg("predicted_range"), 1).alias("avg_predicted_range"))
        .select(
            F.col("window.start").alias("window_start"),
            F.col("window.end").alias("window_end"),
            "make", "ev_type_short", "registrations", "avg_predicted_range",
        )
    )
    q_agg = (
        agg.writeStream.outputMode("append")
        .format("parquet")
        .option("path", f"{config.STREAM_OUT}/windowed")
        .option("checkpointLocation", f"{config.CHECKPOINT}/windowed")
        .trigger(processingTime="10 seconds")
        .start()
    )

    # 2) per-county live counter shown on console (update mode, no watermark needed)
    county = scored.groupBy("county").agg(F.count("*").alias("registrations")).orderBy(F.desc("registrations")).limit(10)
    q_console = (
        county.writeStream.outputMode("complete")
        .format("console")
        .option("truncate", False)
        .option("checkpointLocation", f"{config.CHECKPOINT}/console")
        .trigger(processingTime="10 seconds")
        .start()
    )

    # 3) enriched raw events with predictions (for inspection)
    q_raw = (
        scored.select("event_id", "event_ts", "make", "model", "model_year", "county", "predicted_range")
        .writeStream.outputMode("append")
        .format("parquet")
        .option("path", f"{config.STREAM_OUT}/scored_events")
        .option("checkpointLocation", f"{config.CHECKPOINT}/scored")
        .trigger(processingTime="10 seconds")
        .start()
    )

    spark.streams.awaitAnyTermination(args.timeout)
    for q in (q_agg, q_console, q_raw):
        q.stop()
    spark.stop()


if __name__ == "__main__":
    main()
