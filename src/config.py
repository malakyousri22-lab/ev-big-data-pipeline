"""Shared paths and helpers for the EV pipeline."""
import os

BASE = os.environ.get("PIPELINE_HOME", "/opt/pipeline")
DATA = os.path.join(BASE, "data")

RAW_CSV = os.path.join(DATA, "raw", "Electric_Vehicle_Population_Data.csv")
CLEAN = os.path.join(DATA, "clean")                 # cleaned parquet
ANALYSIS = os.path.join(DATA, "analysis")           # batch aggregates
MODEL = os.path.join(DATA, "model", "range_model")  # saved Spark ML PipelineModel
STREAM_IN = os.path.join(DATA, "stream_in")         # generator writes JSON here
STREAM_OUT = os.path.join(DATA, "stream_out")       # streaming results
CHECKPOINT = os.path.join(DATA, "checkpoints")
REPORT = os.path.join(DATA, "report")


def get_spark(name):
    from pyspark.sql import SparkSession
    return (
        SparkSession.builder.appName(name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.port", "4040")
        .getOrCreate()
    )
