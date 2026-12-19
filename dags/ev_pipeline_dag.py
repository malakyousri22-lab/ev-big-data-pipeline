"""Task 4 - Airflow DAG orchestrating the whole EV pipeline.

check_raw_data -> batch_clean_analyze -> train_model -> (stream_generator || streaming_job) -> validate_report
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

PIPE = "/opt/pipeline"
SRC = f"{PIPE}/src"
SPARK_SUBMIT = "spark-submit --master local[*] --driver-memory 2g"

default_args = {
    "owner": "ev-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
    "email_on_failure": False,
}


def check_raw_data():
    import os

    path = f"{PIPE}/data/raw/Electric_Vehicle_Population_Data.csv"
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"Raw dataset missing: {path}")
    print("Raw dataset found:", os.path.getsize(path), "bytes")


with DAG(
    dag_id="ev_big_data_pipeline",
    description="EV population: Spark SQL -> Spark ML -> Structured Streaming -> report",
    default_args=default_args,
    start_date=datetime(2026, 12, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["spark", "ev", "final-project"],
) as dag:

    check_raw = PythonOperator(task_id="check_raw_data", python_callable=check_raw_data)

    batch = BashOperator(
        task_id="batch_clean_analyze",
        bash_command=f"cd {SRC} && {SPARK_SUBMIT} batch_clean_analyze.py",
    )

    train = BashOperator(
        task_id="train_model",
        bash_command=f"cd {SRC} && {SPARK_SUBMIT} ml_train.py",
    )

    # clean the stream folders so every run starts fresh
    reset_stream = BashOperator(
        task_id="reset_stream_dirs",
        bash_command=f"rm -rf {PIPE}/data/stream_in {PIPE}/data/stream_out {PIPE}/data/checkpoints && mkdir -p {PIPE}/data/stream_in",
    )

    generator = BashOperator(
        task_id="stream_generator",
        bash_command=f"cd {SRC} && python event_generator.py --batches 25 --per-batch 50 --sleep 3",
    )

    streaming = BashOperator(
        task_id="streaming_job",
        bash_command=f"cd {SRC} && {SPARK_SUBMIT} streaming_job.py --timeout 110",
    )

    report = BashOperator(
        task_id="validate_report",
        bash_command=f"cd {SRC} && {SPARK_SUBMIT} validate_report.py",
    )

    check_raw >> batch >> train >> reset_stream >> [generator, streaming] >> report
