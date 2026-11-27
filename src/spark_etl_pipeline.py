"""
Distributed Apache Spark ETL Pipeline for DSASR (ML-1M, ML-100K, Amazon Beauty).

Supports running on a 2-worker Spark Standalone cluster via Docker Compose
(spark://spark-master:7077) or local Spark mode (local[*]).

Produces partitioned Parquet tables ready for PyTorch DSASR training:
  - data_lake/<dataset>/interactions/       (partitioned by context_bin)
  - data_lake/<dataset>/sequences_train/
  - data_lake/<dataset>/sequences_valid/
  - data_lake/<dataset>/sequences_test/
  - data_lake/<dataset>/cans_context_probs/ (CANS co-occurrence probabilities)
  - data_lake/<dataset>/user_meta/
  - data_lake/<dataset>/metadata.json

Usage (from terminal inside Docker or with spark-submit):
  spark-submit --master spark://spark-master:7077 src/spark_etl_pipeline.py --dataset all --benchmark
"""

import argparse
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType, LongType, StringType, StructField, StructType


def create_spark_session(
    app_name: str = "DSASR-Distributed-ETL",
    master: str | None = None,
    driver_host: str | None = None,
    partitions: int = 8,
) -> SparkSession:
    """Create and configure a SparkSession targeting the Docker cluster or local mode."""
    master_url = master or os.environ.get("SPARK_MASTER_URL", "local[*]")
    drv_host = driver_host or os.environ.get("SPARK_DRIVER_HOST")

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master_url)
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.default.parallelism", str(partitions))
        .config("spark.executor.memory", "1500m")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.driver.bindAddress", "0.0.0.0")
    )
    if drv_host and master_url.startswith("spark://"):
        builder = builder.config("spark.driver.host", drv_host)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def _ensure_ml1m_extracted(workspace_dir: Path) -> Path:
    """Ensure MovieLens 1M .dat files exist on the shared volume."""
    candidates = [
        workspace_dir / "src" / "ml-1m",
        workspace_dir / "ml-1m",
        workspace_dir / "dataset" / "ml-1m",
    ]
    for path in candidates:
        if (path / "ratings.dat").exists() and (path / "users.dat").exists():
            return path

    zip_path = workspace_dir / "dataset" / "ml-1m.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Cannot find ml-1m files or {zip_path}")

    out_dir = workspace_dir / "dataset"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    return out_dir / "ml-1m"


def _ensure_ml100k_extracted(workspace_dir: Path) -> Path:
    """Ensure MovieLens 100K u.data/u.user files exist on the shared volume."""
    candidates = [
        workspace_dir / "src" / "ml-100k",
        workspace_dir / "ml-100k",
        workspace_dir / "dataset" / "ml-100k",
    ]
    for path in candidates:
        if (path / "u.data").exists() and (path / "u.user").exists():
            return path

    zip_path = workspace_dir / "dataset" / "ml-100k.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Cannot find ml-100k files or {zip_path}")

    out_dir = workspace_dir / "dataset"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    return out_dir / "ml-100k"


def load_raw_spark(spark: SparkSession, dataset_name: str, workspace_dir: Path, num_partitions: int = 8):
    """Ingest raw interactions and user metadata into distributed Spark DataFrames."""
    if dataset_name == "ml1m":
        ml_dir = _ensure_ml1m_extracted(workspace_dir)
        # MovieLens ratings.dat uses '::' delimiter
        ratings_raw = spark.read.text(str(ml_dir / "ratings.dat"))
        ratings = ratings_raw.select(
            F.split(F.col("value"), "::").getItem(0).cast(StringType()).alias("user_id"),
            F.split(F.col("value"), "::").getItem(1).cast(StringType()).alias("item_id"),
            F.split(F.col("value"), "::").getItem(2).cast(FloatType()).alias("rating"),
            F.split(F.col("value"), "::").getItem(3).cast(LongType()).alias("timestamp"),
        ).repartition(num_partitions)

        users_raw = spark.read.text(str(ml_dir / "users.dat"))
        users = users_raw.select(
            F.split(F.col("value"), "::").getItem(0).cast(StringType()).alias("user_id"),
            F.split(F.col("value"), "::").getItem(1).cast(StringType()).alias("gender"),
            F.split(F.col("value"), "::").getItem(2).cast(FloatType()).alias("age"),
            F.split(F.col("value"), "::").getItem(3).cast(StringType()).alias("occupation"),
        )
        return ratings, users, {"short_len": 10, "long_len": 50, "min_hist": 5, "min_k_core": 0}

    if dataset_name == "ml100k":
        ml_dir = _ensure_ml100k_extracted(workspace_dir)
        ratings_schema = StructType([
            StructField("user_id", StringType(), False),
            StructField("item_id", StringType(), False),
            StructField("rating", FloatType(), False),
            StructField("timestamp", LongType(), False),
        ])
        ratings = (
            spark.read.option("sep", "\t")
            .schema(ratings_schema)
            .csv(str(ml_dir / "u.data"))
            .repartition(num_partitions)
        )
        users_raw = spark.read.text(str(ml_dir / "u.user"))
        users = users_raw.select(
            F.split(F.col("value"), r"\|").getItem(0).cast(StringType()).alias("user_id"),
            F.split(F.col("value"), r"\|").getItem(2).cast(StringType()).alias("gender"),
            F.split(F.col("value"), r"\|").getItem(1).cast(FloatType()).alias("age"),
            F.split(F.col("value"), r"\|").getItem(3).cast(StringType()).alias("occupation"),
        )
        return ratings, users, {"short_len": 10, "long_len": 50, "min_hist": 5, "min_k_core": 0}

    if dataset_name == "beauty":
        csv_path = workspace_dir / "dataset" / "amazon_beauty.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Cannot find {csv_path}")
        beauty_schema = StructType([
            StructField("user_id", StringType(), False),
            StructField("item_id", StringType(), False),
            StructField("rating", FloatType(), False),
            StructField("timestamp", LongType(), False),
        ])
        ratings = (
            spark.read.option("header", "true")
            .schema(beauty_schema)
            .csv(str(csv_path))
            .repartition(num_partitions)
        )
        return ratings, None, {"short_len": 5, "long_len": 20, "min_hist": 5, "min_k_core": 5}

    raise ValueError(f"Unsupported dataset: {dataset_name}. Choose from: ml1m, ml100k, beauty")


def _assign_distributed_id(spark: SparkSession, df_distinct, col_name: str, id_name: str):
    """Assign consecutive 0-based integer IDs in parallel via RDD zipWithIndex (avoids single-partition Window)."""
    ordered_rdd = df_distinct.orderBy(col_name).rdd.map(lambda r: r[0]).zipWithIndex()
    schema = StructType([
        StructField(col_name, StringType(), False),
        StructField(id_name, IntegerType(), False),
    ])
    return spark.createDataFrame(ordered_rdd.map(lambda kv: (kv[0], int(kv[1]))), schema=schema)


def run_spark_etl(
    spark: SparkSession,
    dataset_name: str,
    workspace_dir: Path,
    output_root: Path,
    num_partitions: int = 8,
    cans_alpha: float = 0.5,
    max_train_samples: int | None = None,
) -> dict:
    """
    Execute end-to-end distributed Spark ETL:
      1. Ingest across partitions
      2. Deduplicate (latest timestamp) + optional k-core filtering
      3. Distributed user/item indexing + 8-bin temporal context engineering
      4. Distributed Window sequence generation (short/long + Leave-One-Out splits)
      5. Distributed CANS context-item probability matrix
      6. Export partitioned Parquet Data Lake
    """
    t0 = time.perf_counter()
    ratings_df, users_df, cfg = load_raw_spark(spark, dataset_name, workspace_dir, num_partitions)
    raw_count = ratings_df.count()

    # Step 1: Deduplicate (user_id, item_id) keeping latest timestamp
    dedup_win = Window.partitionBy("user_id", "item_id").orderBy(F.col("timestamp").desc())
    df_clean = (
        ratings_df.withColumn("_rn", F.row_number().over(dedup_win))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    # Step 2: Distributed k-core filtering (e.g., 5-core for Amazon Beauty)
    min_k = cfg["min_k_core"]
    if min_k > 0:
        # Run 2 passes of distributed k-core filtering via Spark joins
        for _ in range(2):
            u_cnt = df_clean.groupBy("user_id").count().filter(F.col("count") >= min_k).select("user_id")
            i_cnt = df_clean.groupBy("item_id").count().filter(F.col("count") >= min_k).select("item_id")
            df_clean = df_clean.join(u_cnt, on="user_id", how="inner").join(i_cnt, on="item_id", how="inner")

    # Also enforce MIN_HIST on users
    u_valid = df_clean.groupBy("user_id").count().filter(F.col("count") >= cfg["min_hist"]).select("user_id")
    df_clean = df_clean.join(u_valid, on="user_id", how="inner")

    # Step 3: Distributed consecutive ID indexing (0-indexed, parallel zipWithIndex)
    user_map = _assign_distributed_id(spark, df_clean.select("user_id").distinct(), "user_id", "user_idx")
    item_map = _assign_distributed_id(spark, df_clean.select("item_id").distinct(), "item_id", "movie_idx")

    df_idx = (
        df_clean.join(F.broadcast(user_map) if dataset_name != "beauty" else user_map, on="user_id", how="inner")
        .join(F.broadcast(item_map) if dataset_name != "beauty" else item_map, on="item_id", how="inner")
    )

    # Step 4: Temporal context engineering (4 day-parts x 2 weekday/weekend = 8 bins)
    hour_col = ((F.col("timestamp") / F.lit(3600)).cast(LongType()) % 24)
    day_type_col = F.when((((F.col("timestamp") / F.lit(86400)).cast(LongType()) + 4) % 7) >= 5, 1).otherwise(0)
    day_part_col = (
        F.when(hour_col <= 5, 0)
        .when(hour_col <= 11, 1)
        .when(hour_col <= 17, 2)
        .otherwise(3)
    )
    df_idx = df_idx.withColumn("context_bin", (day_part_col * 2 + day_type_col).cast(IntegerType()))

    # Step 5: Demographics encoding (distributed MinMax + categorical index)
    if users_df is not None:
        age_stats = users_df.agg(F.min("age").alias("min_a"), F.max("age").alias("max_a")).collect()[0]
        min_a = float(age_stats["min_a"])
        span_a = max(float(age_stats["max_a"]) - min_a, 1.0)

        g_map = _assign_distributed_id(spark, users_df.select("gender").distinct(), "gender", "gender_enc")
        o_map = _assign_distributed_id(spark, users_df.select("occupation").distinct(), "occupation", "occ_enc")
        user_meta_df = (
            user_map.join(users_df, on="user_id", how="left")
            .join(F.broadcast(g_map), on="gender", how="left")
            .join(F.broadcast(o_map), on="occupation", how="left")
            .select(
                "user_idx",
                ((F.col("age") - F.lit(min_a)) / F.lit(span_a)).cast(FloatType()).alias("age_norm"),
                F.coalesce(F.col("gender_enc"), F.lit(0)).alias("gender_enc"),
                F.coalesce(F.col("occ_enc"), F.lit(0)).alias("occ_enc"),
            )
        )
    else:
        user_meta_df = user_map.select(
            "user_idx",
            F.lit(0.5).cast(FloatType()).alias("age_norm"),
            F.lit(0).cast(IntegerType()).alias("gender_enc"),
            F.lit(0).cast(IntegerType()).alias("occ_enc"),
        )

    df_idx = df_idx.repartition(num_partitions, "user_idx").cache()
    n_interactions = df_idx.count()
    n_users = user_map.count()
    n_items = item_map.count()

    # Step 6: Distributed Sequence Generation & Leave-One-Out Split via Spark Window
    seq_win = Window.partitionBy("user_idx").orderBy(F.col("timestamp").asc(), F.col("movie_idx").asc())
    df_seq = (
        df_idx.withColumn("step_idx", F.row_number().over(seq_win))
        .withColumn("total_len", F.count("*").over(Window.partitionBy("user_idx")))
    )

    # Full ordered arrays per user (computed in parallel across workers)
    user_seqs = (
        df_seq.groupBy("user_idx")
        .agg(
            F.sort_array(
                F.collect_list(F.struct("step_idx", "movie_idx", "timestamp", "context_bin"))
            ).alias("events")
        )
        .select(
            "user_idx",
            F.expr("transform(events, x -> x.movie_idx)").alias("all_items"),
            F.expr("transform(events, x -> x.timestamp)").alias("all_ts"),
            F.expr("transform(events, x -> x.context_bin)").alias("all_ctx"),
        )
        .cache()
    )

    long_len = cfg["long_len"]
    short_len = cfg["short_len"]

    # Leave-one-out: valid = all_items[-2], test = all_items[-1], train = all_items[:-2]
    valid_df = user_seqs.filter(F.size("all_items") >= 3).select(
        "user_idx",
        F.expr(f"slice(slice(all_items, 1, size(all_items) - 2), greatest(1, size(all_items) - 2 - {long_len} + 1), {long_len})").alias("long_seq"),
        F.expr(f"slice(slice(all_ts, 1, size(all_ts) - 2), greatest(1, size(all_ts) - 2 - {long_len} + 1), {long_len})").alias("long_ts"),
        F.element_at("all_items", -2).alias("target_item"),
        F.element_at("all_ts", -2).alias("target_ts"),
        F.element_at("all_ctx", -2).alias("target_ctx"),
    )

    test_df = user_seqs.filter(F.size("all_items") >= 3).select(
        "user_idx",
        F.expr(f"slice(slice(all_items, 1, size(all_items) - 1), greatest(1, size(all_items) - 1 - {long_len} + 1), {long_len})").alias("long_seq"),
        F.expr(f"slice(slice(all_ts, 1, size(all_ts) - 1), greatest(1, size(all_ts) - 1 - {long_len} + 1), {long_len})").alias("long_ts"),
        F.element_at("all_items", -1).alias("target_item"),
        F.element_at("all_ts", -1).alias("target_ts"),
        F.element_at("all_ctx", -1).alias("target_ctx"),
    )

    # Distributed training samples: every prefix i in [1, len(train_hist) - 1]
    train_prefixes = (
        user_seqs.select(
            "user_idx",
            F.expr("slice(all_items, 1, size(all_items) - 2)").alias("tr_items"),
            F.expr("slice(all_ts, 1, size(all_ts) - 2)").alias("tr_ts"),
            F.expr("slice(all_ctx, 1, size(all_ctx) - 2)").alias("tr_ctx"),
        )
        .filter(F.size("tr_items") >= 2)
        .withColumn("pos_idx", F.explode(F.sequence(F.lit(2), F.size("tr_items"))))
        .select(
            "user_idx",
            F.expr(f"slice(tr_items, greatest(1, pos_idx - {long_len}), least({long_len}, pos_idx - 1))").alias("long_seq"),
            F.expr(f"slice(tr_ts, greatest(1, pos_idx - {long_len}), least({long_len}, pos_idx - 1))").alias("long_ts"),
            F.expr(f"slice(tr_items, greatest(1, pos_idx - {short_len}), least({short_len}, pos_idx - 1))").alias("short_seq"),
            F.element_at("tr_items", F.col("pos_idx")).alias("target_item"),
            F.element_at("tr_ts", F.col("pos_idx")).alias("target_ts"),
            F.element_at("tr_ctx", F.col("pos_idx")).alias("target_ctx"),
        )
    )
    if max_train_samples:
        train_prefixes = train_prefixes.limit(max_train_samples)

    # Step 7: Distributed CANS context-item co-occurrence probabilities
    cans_raw = df_idx.groupBy("context_bin", "movie_idx").count()
    cans_smoothed = cans_raw.withColumn("smooth_w", F.pow(F.col("count").cast(FloatType()), F.lit(cans_alpha)))
    ctx_win = Window.partitionBy("context_bin")
    cans_probs_df = cans_smoothed.withColumn(
        "prob", (F.col("smooth_w") / F.sum("smooth_w").over(ctx_win)).cast(FloatType())
    ).select("context_bin", "movie_idx", "count", "prob")

    # Step 8: Write Partitioned Parquet Data Lake
    ds_out = output_root / dataset_name
    ds_out.mkdir(parents=True, exist_ok=True)

    df_idx.write.mode("overwrite").partitionBy("context_bin").parquet(str(ds_out / "interactions"))
    train_prefixes.write.mode("overwrite").parquet(str(ds_out / "sequences_train"))
    valid_df.write.mode("overwrite").parquet(str(ds_out / "sequences_valid"))
    test_df.write.mode("overwrite").parquet(str(ds_out / "sequences_test"))
    cans_probs_df.write.mode("overwrite").parquet(str(ds_out / "cans_context_probs"))
    user_meta_df.write.mode("overwrite").parquet(str(ds_out / "user_meta"))

    n_train = train_prefixes.count()
    n_valid = valid_df.count()
    n_test = test_df.count()

    elapsed = time.perf_counter() - t0
    summary = {
        "dataset": dataset_name,
        "spark_master": spark.sparkContext.master,
        "partitions": num_partitions,
        "raw_rows": raw_count,
        "filtered_interactions": n_interactions,
        "n_users": n_users,
        "n_items": n_items,
        "n_train_sequences": n_train,
        "n_valid_sequences": n_valid,
        "n_test_sequences": n_test,
        "short_len": short_len,
        "long_len": long_len,
        "elapsed_sec": round(elapsed, 3),
        "output_dir": str(ds_out),
    }

    with open(ds_out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    df_idx.unpersist()
    user_seqs.unpersist()
    return summary


def run_pandas_baseline(dataset_name: str, workspace_dir: Path, scale_factor: int = 1) -> float:
    """Single-node Pandas baseline timing on the same preprocessing logic for benchmarking."""
    t0 = time.perf_counter()
    if dataset_name == "ml1m":
        ml_dir = _ensure_ml1m_extracted(workspace_dir)
        df = pd.read_csv(
            ml_dir / "ratings.dat",
            sep="::",
            engine="python",
            names=["user_id", "item_id", "rating", "timestamp"],
        )
    elif dataset_name == "ml100k":
        ml_dir = _ensure_ml100k_extracted(workspace_dir)
        df = pd.read_csv(
            ml_dir / "u.data",
            sep="\t",
            names=["user_id", "item_id", "rating", "timestamp"],
        )
    elif dataset_name == "beauty":
        df = pd.read_csv(workspace_dir / "dataset" / "amazon_beauty.csv")
        df.columns = ["user_id", "item_id", "rating", "timestamp"]
    else:
        raise ValueError(dataset_name)

    if scale_factor > 1:
        dfs = []
        for s in range(scale_factor):
            chunk = df.copy()
            chunk["user_id"] = chunk["user_id"].astype(str) + f"_s{s}"
            dfs.append(chunk)
        df = pd.concat(dfs, ignore_index=True)

    df = df.sort_values(["user_id", "timestamp"]).drop_duplicates(subset=["user_id", "item_id"], keep="last")
    if dataset_name == "beauty":
        for _ in range(2):
            uc = df["user_id"].value_counts()
            ic = df["item_id"].value_counts()
            df = df[df["user_id"].isin(uc[uc >= 5].index) & df["item_id"].isin(ic[ic >= 5].index)]

    df["user_idx"] = df["user_id"].astype("category").cat.codes
    df["movie_idx"] = df["item_id"].astype("category").cat.codes
    hour = (df["timestamp"] // 3600) % 24
    day_type = ((df["timestamp"] // 86400 + 4) % 7 >= 5).astype(int)
    day_part = pd.cut(hour, bins=[-1, 5, 11, 17, 24], labels=[0, 1, 2, 3]).astype(int)
    df["context_bin"] = day_part * 2 + day_type

    # Group sequence generation
    _ = df.groupby("user_idx")["movie_idx"].apply(list)
    return round(time.perf_counter() - t0, 3)


def run_scalability_benchmark(spark: SparkSession, workspace_dir: Path, output_root: Path) -> pd.DataFrame:
    """Compare single-node Pandas vs 2-worker Spark cluster across dataset scales."""
    results = []
    # Benchmark on ML-100K, ML-1M, and Beauty (2M raw rows)
    for ds in ["ml100k", "ml1m", "beauty"]:
        print(f"\n[Benchmark] Running Pandas single-node on {ds} ...")
        t_pd = run_pandas_baseline(ds, workspace_dir, scale_factor=1)

        print(f"[Benchmark] Running Distributed Spark (master={spark.sparkContext.master}) on {ds} ...")
        res_sp = run_spark_etl(spark, ds, workspace_dir, output_root, num_partitions=8)
        t_sp = res_sp["elapsed_sec"]

        results.append({
            "Dataset": ds,
            "Raw_Rows": res_sp["raw_rows"],
            "Filtered_Rows": res_sp["filtered_interactions"],
            "Pandas_Sec": t_pd,
            "Spark_2Node_Sec": t_sp,
            "Speedup": round(t_pd / max(t_sp, 1e-3), 2),
        })

    bench_df = pd.DataFrame(results)
    bench_path = output_root / "spark_vs_pandas_benchmark.csv"
    bench_df.to_csv(bench_path, index=False)
    print("\n" + "=" * 75)
    print("BENCHMARK: PANDAS (SINGLE-NODE) vs. APACHE SPARK (DISTRIBUTED)")
    print("=" * 75)
    print(bench_df.to_string(index=False))
    print(f"\nSaved benchmark results to {bench_path}")
    return bench_df


def main():
    parser = argparse.ArgumentParser(description="DSASR Distributed Spark ETL")
    parser.add_argument("--dataset", default="all", choices=["ml100k", "ml1m", "beauty", "all"])
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--output", default="/workspace/data_lake")
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    workspace_dir = Path(args.workspace)
    if not workspace_dir.exists():
        workspace_dir = Path(__file__).resolve().parent.parent
    output_root = Path(args.output)
    if not output_root.parent.exists():
        output_root = workspace_dir / "data_lake"
    output_root.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session(partitions=args.partitions)
    print(f"Connected to Spark Master: {spark.sparkContext.master}")

    try:
        if args.benchmark:
            run_scalability_benchmark(spark, workspace_dir, output_root)
        else:
            targets = ["ml100k", "ml1m", "beauty"] if args.dataset == "all" else [args.dataset]
            for ds in targets:
                summary = run_spark_etl(spark, ds, workspace_dir, output_root, num_partitions=args.partitions)
                print(json.dumps(summary, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
