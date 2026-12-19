"""Task 3 - Spark ML: predict electric range of an EV.

Regression on the cleaned parquet (rows with a known range only).
Saves the fitted PipelineModel, which the streaming job later reuses.
"""
import json
import os

import config
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor


def main():
    spark = config.get_spark("EV-ML")
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.parquet(config.CLEAN).filter("range_known IS NOT NULL")
    df = df.select("make", "model", "ev_type_short", "county", "model_year", "range_known").dropna()
    print("Training rows:", df.count())

    train, test = df.randomSplit([0.8, 0.2], seed=42)

    cat_cols = ["make", "model", "ev_type_short", "county"]
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in cat_cols]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in cat_cols],
        outputCols=[f"{c}_vec" for c in cat_cols],
        handleInvalid="keep",
    )
    assembler = VectorAssembler(inputCols=[f"{c}_vec" for c in cat_cols] + ["model_year"], outputCol="features")

    candidates = {
        "LinearRegression": LinearRegression(featuresCol="features", labelCol="range_known"),
        "RandomForest": RandomForestRegressor(
            featuresCol="features", labelCol="range_known", numTrees=60, maxDepth=12, maxBins=512, seed=42
        ),
        "GBT": GBTRegressor(
            featuresCol="features", labelCol="range_known", maxIter=40, maxDepth=6, maxBins=512, seed=42
        ),
    }

    rmse_ev = RegressionEvaluator(labelCol="range_known", predictionCol="prediction", metricName="rmse")
    mae_ev = RegressionEvaluator(labelCol="range_known", predictionCol="prediction", metricName="mae")
    r2_ev = RegressionEvaluator(labelCol="range_known", predictionCol="prediction", metricName="r2")

    results, best_name, best_model, best_rmse = {}, None, None, float("inf")
    for name, algo in candidates.items():
        model = Pipeline(stages=indexers + [encoder, assembler, algo]).fit(train)
        pred = model.transform(test)
        m = {"rmse": rmse_ev.evaluate(pred), "mae": mae_ev.evaluate(pred), "r2": r2_ev.evaluate(pred)}
        results[name] = m
        print(f"{name}: {m}")
        if m["rmse"] < best_rmse:
            best_name, best_model, best_rmse = name, model, m["rmse"]

    print("Best model:", best_name)
    best_model.write().overwrite().save(config.MODEL)

    os.makedirs(config.REPORT, exist_ok=True)
    with open(os.path.join(config.REPORT, "ml_metrics.json"), "w") as f:
        json.dump({"best": best_name, "results": results}, f, indent=2)

    best_model.transform(test).select("make", "model", "model_year", "range_known", "prediction").show(10)
    spark.stop()


if __name__ == "__main__":
    main()
