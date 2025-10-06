import os
import time
import cudf
import numpy as np
import pandas as pd

from cuml.ensemble import RandomForestClassifier as cuRF
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# -------------------------------
# CONFIG
# -------------------------------
DATA_PATH = "breast-cancer_scale.txt"
N_TREES = 100
MAX_DEPTH = 10
TEST_SIZE = 0.25
RANDOM_STATE = 42
RESULTS_FILE = "benchmark_results.csv"

# -------------------------------
# SPARK PIPELINE (CPU)
# -------------------------------
def run_spark_pipeline():
    print("\n🧠 Running SparkML RandomForest (CPU)...")

    spark = SparkSession.builder.appName("Spark RF Benchmark").getOrCreate()
    data = spark.read.format("libsvm").load(DATA_PATH)
    train_data, test_data = data.randomSplit([1 - TEST_SIZE, TEST_SIZE], seed=RANDOM_STATE)

    rf = RandomForestClassifier(labelCol="label", featuresCol="features",
                                numTrees=N_TREES, maxDepth=MAX_DEPTH)

    # Train
    start = time.time()
    model = rf.fit(train_data)
    train_time = time.time() - start

    # Predict
    start = time.time()
    predictions = model.transform(test_data)
    pred_time = time.time() - start

    # Accuracy
    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    accuracy = evaluator.evaluate(predictions)

    spark.stop()

    print(f"✅ Spark done. Train: {train_time:.3f}s | Predict: {pred_time:.3f}s | Acc: {accuracy:.4f}")
    return {"framework": "SparkML", "train_time": train_time, "pred_time": pred_time, "accuracy": accuracy}

# -------------------------------
# RAPIDS PIPELINE (GPU)
# -------------------------------
def run_rapids_pipeline():
    print("\n⚡ Running RAPIDS cuML RandomForest (GPU)...")

    X, y = load_svmlight_file(DATA_PATH)
    X = X.astype(np.float32).toarray()        # ensure float32 for GPU
    y = np.where(y == y.min(), 0, 1)          # normalize labels to 0/1

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    X_train_cudf = cudf.DataFrame(X_train)
    X_test_cudf = cudf.DataFrame(X_test)
    y_train_cudf = cudf.Series(y_train)

    model = cuRF(n_estimators=N_TREES, max_depth=MAX_DEPTH, min_samples_leaf=2)

    # Train
    start = time.time()
    model.fit(X_train_cudf, y_train_cudf)
    train_time = time.time() - start

    # Predict
    start = time.time()
    y_pred = model.predict(X_test_cudf)
    pred_time = time.time() - start

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred.to_numpy())

    print(f"✅ RAPIDS done. Train: {train_time:.3f}s | Predict: {pred_time:.3f}s | Acc: {accuracy:.4f}")
    return {"framework": "RAPIDS cuML", "train_time": train_time, "pred_time": pred_time, "accuracy": accuracy}

# -------------------------------
# MAIN
# -------------------------------
def main():
    print("\n🏁 Starting GPU vs CPU benchmark (RAPIDS cuML vs SparkML)\n")

    results = [run_spark_pipeline(), run_rapids_pipeline()]
    df = pd.DataFrame(results)

    # Compute speedups
    df["speedup_train"] = df.loc[df["framework"] == "SparkML", "train_time"].values[0] / df["train_time"]
    df["speedup_predict"] = df.loc[df["framework"] == "SparkML", "pred_time"].values[0] / df["pred_time"]

    print("\n📊 Results Summary:\n")
    print(df.round(4))

    # Save results to CSV
    df.to_csv(RESULTS_FILE, index=False)
    print(f"\n💾 Results saved to {RESULTS_FILE}")

    # -------------------------------
    # TIMING GRAPH (saved as PNG)
    # -------------------------------
    import matplotlib
    matplotlib.use("Agg")  # use non-GUI backend for Docker
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    bars1 = plt.bar(df["framework"], df["train_time"], label="Training Time (s)")
    bars2 = plt.bar(df["framework"], df["pred_time"], label="Prediction Time (s)", alpha=0.7)

    # Label bars with values
    for bar in bars1 + bars2:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.2f}s",
                 ha="center", va="bottom", fontsize=8)

    plt.title("⏱️ CPU vs GPU RandomForest Timing Comparison")
    plt.ylabel("Seconds")
    plt.legend()
    plt.tight_layout()
    plt.savefig("timing_comparison.png", dpi=150)

    print("\n📈 Timing comparison graph saved as 'timing_comparison.png'")
    print("\n✅ Benchmark completed successfully!\n")


# -------------------------------
# ENTRY POINT
# -------------------------------
if __name__ == "__main__":
    main()
# 