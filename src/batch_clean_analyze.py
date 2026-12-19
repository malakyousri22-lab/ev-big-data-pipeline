"""Task 1 - Batch processing with Spark SQL.

Reads the raw EV population CSV, cleans it, writes clean parquet and runs
business analysis queries whose results are saved as parquet/CSV.
"""
import config
from pyspark.sql import functions as F


def main():
    spark = config.get_spark("EV-Batch")
    spark.sparkContext.setLogLevel("WARN")

    raw = spark.read.option("header", True).option("inferSchema", True).csv(config.RAW_CSV)

    # normalize column names: "VIN (1-10)" -> vin_1_10, "Electric Range" -> electric_range ...
    for c in raw.columns:
        new = "".join(ch.lower() if ch.isalnum() else "_" for ch in c).strip("_")
        while "__" in new:
            new = new.replace("__", "_")
        raw = raw.withColumnRenamed(c, new)
    df = raw
    print("Columns:", df.columns)

    # rename long names to short stable ones (match by prefix so small header changes do not break it)
    def find(prefix):
        return next(c for c in df.columns if c.startswith(prefix))

    mapping = {
        find("vin"): "vin",
        find("postal"): "postal_code",
        find("model_year"): "model_year",
        find("electric_vehicle_type"): "ev_type",
        find("clean_alternative"): "cafv",
        find("electric_range"): "electric_range",
        find("legislative"): "legislative_district",
        find("dol_vehicle"): "dol_vehicle_id",
        find("vehicle_location"): "vehicle_location",
        find("electric_utility"): "electric_utility",
    }
    for old, new in mapping.items():
        df = df.withColumnRenamed(old, new)

    # ---------- cleaning ----------
    df = (
        df.withColumn("model_year", F.col("model_year").cast("int"))
        .withColumn("electric_range", F.col("electric_range").cast("int"))
        .withColumn("postal_code", F.col("postal_code").cast("string"))
        .withColumn("make", F.upper(F.trim(F.col("make"))))
        .withColumn("model", F.upper(F.trim(F.col("model"))))
        .withColumn("county", F.trim(F.col("county")))
        .withColumn("city", F.trim(F.col("city")))
    )
    # keep only plausible rows
    df = df.filter(F.col("vin").isNotNull() & F.col("make").isNotNull() & F.col("model").isNotNull())
    df = df.filter(F.col("model_year").between(1995, 2030))
    df = df.dropDuplicates(["dol_vehicle_id"]) if "dol_vehicle_id" in df.columns else df.dropDuplicates()

    # parse POINT (lon lat)
    df = (
        df.withColumn("lon", F.regexp_extract("vehicle_location", r"POINT \(([-\d\.]+) ([-\d\.]+)\)", 1).cast("double"))
        .withColumn("lat", F.regexp_extract("vehicle_location", r"POINT \(([-\d\.]+) ([-\d\.]+)\)", 2).cast("double"))
    )
    # short EV type: BEV / PHEV
    df = df.withColumn(
        "ev_type_short",
        F.when(F.col("ev_type").contains("Battery"), "BEV").otherwise("PHEV"),
    )
    # electric_range == 0 means "range not researched" in this dataset -> null for analysis
    df = df.withColumn(
        "range_known", F.when(F.col("electric_range") > 0, F.col("electric_range"))
    )

    df.write.mode("overwrite").parquet(config.CLEAN)
    clean = spark.read.parquet(config.CLEAN)
    clean.createOrReplaceTempView("ev")
    print("Clean rows:", clean.count())

    # ---------- analysis (Spark SQL) ----------
    queries = {
        "top_makes": """
            SELECT make, COUNT(*) AS vehicles
            FROM ev GROUP BY make ORDER BY vehicles DESC LIMIT 20""",
        "top_models": """
            SELECT make, model, COUNT(*) AS vehicles
            FROM ev GROUP BY make, model ORDER BY vehicles DESC LIMIT 20""",
        "bev_vs_phev_by_year": """
            SELECT model_year,
                   SUM(CASE WHEN ev_type_short='BEV' THEN 1 ELSE 0 END)  AS bev,
                   SUM(CASE WHEN ev_type_short='PHEV' THEN 1 ELSE 0 END) AS phev,
                   ROUND(100*SUM(CASE WHEN ev_type_short='BEV' THEN 1 ELSE 0 END)/COUNT(*),1) AS bev_pct
            FROM ev GROUP BY model_year ORDER BY model_year""",
        "avg_range_by_year_type": """
            SELECT model_year, ev_type_short,
                   ROUND(AVG(range_known),1) AS avg_range, COUNT(range_known) AS n
            FROM ev GROUP BY model_year, ev_type_short ORDER BY model_year, ev_type_short""",
        "avg_range_by_make": """
            SELECT make, ROUND(AVG(range_known),1) AS avg_range, COUNT(range_known) AS n
            FROM ev GROUP BY make HAVING COUNT(range_known) >= 50 ORDER BY avg_range DESC""",
        "top_counties": """
            SELECT county, COUNT(*) AS vehicles,
                   ROUND(100*COUNT(*)/SUM(COUNT(*)) OVER (),2) AS pct
            FROM ev GROUP BY county ORDER BY vehicles DESC LIMIT 20""",
        "top_cities": """
            SELECT city, county, COUNT(*) AS vehicles
            FROM ev GROUP BY city, county ORDER BY vehicles DESC LIMIT 20""",
        "top_utilities": """
            SELECT electric_utility, COUNT(*) AS vehicles
            FROM ev GROUP BY electric_utility ORDER BY vehicles DESC LIMIT 15""",
        "cafv_eligibility": """
            SELECT cafv, ev_type_short, COUNT(*) AS vehicles
            FROM ev GROUP BY cafv, ev_type_short ORDER BY vehicles DESC""",
        "make_rank_by_county": """
            SELECT county, make, vehicles, rnk FROM (
              SELECT county, make, COUNT(*) AS vehicles,
                     RANK() OVER (PARTITION BY county ORDER BY COUNT(*) DESC) AS rnk
              FROM ev GROUP BY county, make) t
            WHERE rnk <= 3 ORDER BY county, rnk""",
    }
    for name, q in queries.items():
        res = spark.sql(q)
        res.write.mode("overwrite").parquet(f"{config.ANALYSIS}/{name}")
        print(f"\n=== {name} ===")
        res.show(10, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
