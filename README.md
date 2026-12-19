# EV Big Data Pipeline (Spark SQL + Structured Streaming + Spark ML + Airflow)

End-to-end big data pipeline on the **Electric Vehicle Population Data** (Washington State, Dept. of Licensing).

## Dataset
- Source: Washington State "Electric Vehicle Population Data" (data.wa.gov), CSV, one row per registered EV.
- Key columns: VIN, County, City, Postal Code, Model Year, Make, Model, Electric Vehicle Type (BEV/PHEV),
  CAFV eligibility, Electric Range, Legislative District, DOL Vehicle ID, Vehicle Location (POINT), Electric Utility.
- Put the file at `data/raw/Electric_Vehicle_Population_Data.csv`.

## Architecture

```
raw CSV -> [Task1 Spark SQL: clean + analysis] -> clean parquet + aggregates
                         |
                         v
          [Task3 Spark ML: train range model] -> saved PipelineModel
                         |
 event_generator (simulated live registrations, JSON files)
                         |
                         v
          [Task2 Structured Streaming: windowed counts + live ML scoring]
                         |
                         v
          validate_report -> data/report/pipeline_report.json

All steps orchestrated by one Airflow DAG (Task4): ev_big_data_pipeline (@daily)
```

The tasks are connected: batch output feeds ML training, the trained model is loaded by the streaming job to
score live events, and Airflow runs everything in order and validates the results.

## Tasks
| Task | File | What it does |
|---|---|---|
| 1. Batch (Spark SQL) | `src/batch_clean_analyze.py` | Renames columns, casts types, removes duplicates/invalid rows, parses POINT to lat/lon, writes clean parquet, runs 10 SQL analyses (top makes/models, BEV vs PHEV by year, avg range by year/make, top counties/cities/utilities, CAFV eligibility, top-3 makes per county with window functions) |
| 2. Streaming | `src/event_generator.py`, `src/streaming_job.py` | Generator simulates new EV registrations (sampled from real data) as JSON files; Spark Structured Streaming reads them, scores with the ML model, computes 30s windowed counts per make/type with watermark, live top-counties on console, writes parquet |
| 3. ML (Spark ML) | `src/ml_train.py` | Predicts **Electric Range** (regression). Pipeline: StringIndexer -> OneHotEncoder -> VectorAssembler -> LinearRegression / RandomForest / GBT. 80/20 split, RMSE / MAE / R2, best model saved |
| 4. Airflow | `dags/ev_pipeline_dag.py` | `check_raw_data -> batch_clean_analyze -> train_model -> reset_stream_dirs -> [stream_generator, streaming_job] -> validate_report`, daily schedule, 2 retries, `max_active_runs=1` |

## How to run (Docker)
```bash
# 1) put the dataset in data/raw/Electric_Vehicle_Population_Data.csv
# 2) Linux/WSL only: echo "AIRFLOW_UID=$(id -u)" > .env
docker compose build
docker compose up airflow-init
docker compose up -d
```
- Airflow UI: http://localhost:8080 (admin / admin) -> unpause and trigger `ev_big_data_pipeline`.
- Spark UI: http://localhost:4040 while a Spark task is running (each task is a separate Spark application).

### Run without Airflow (local, needs Java 11/17 + `pip install pyspark==3.5.1 pandas pyarrow`)
```bash
export PIPELINE_HOME=$(pwd)
cd src
spark-submit batch_clean_analyze.py
spark-submit ml_train.py
python event_generator.py --batches 25 --per-batch 50 --sleep 3 &   # terminal 2
spark-submit streaming_job.py --timeout 110
spark-submit validate_report.py
```

## Spark UI - what to look at
- **Jobs / Stages**: each action (count, write, show) is a job; shuffle stages come from groupBy/window/orderBy.
- **SQL tab**: physical plans of the Spark SQL queries (scans, exchanges, aggregates).
- **Executors**: memory, GC and task time of the local driver/executor.
- **Structured Streaming tab**: input rate, processing rate, batch duration of each streaming query.

## Outputs
`data/clean`, `data/analysis/*`, `data/model/range_model`, `data/stream_out/{windowed,scored_events}`,
`data/report/{ml_metrics,pipeline_report}.json`.

## Team
MALAK YOUSRI 42310432
TASNEEM ESSAM 42310516
ASMAA KHAIRY 42310020
ESRAA KHATEEB 42310532
