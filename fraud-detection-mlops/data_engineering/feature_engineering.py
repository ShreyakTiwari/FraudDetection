"""
feature_engineering.py
-----------------------
PySpark-based feature engineering pipeline for the IEEE-CIS Fraud Detection dataset.

Steps:
  1. Join transaction + identity tables on TransactionID
  2. Drop columns with >90% null values
  3. Engineer velocity / aggregation features (transaction counts & amounts per card/user)
  4. Label-encode high-cardinality categoricals with frequency encoding
  5. Fill remaining nulls with sensible defaults
  6. Output a clean feature Parquet ready for ML training

Run locally:
    python feature_engineering.py --input_dir ./data/parquet --output_dir ./data/features

Run on Databricks (notebook cell):
    %run /Repos/your-repo/data_engineering/feature_engineering.py
"""

import argparse
import logging
from pathlib import Path

from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

TARGET_COL = "isFraud"
JOIN_KEY = "TransactionID"
MAX_NULL_RATIO = 0.9          # Drop columns with more than 90% nulls
HIGH_CARD_THRESHOLD = 50      # Frequency-encode cols with more than 50 unique values

# Columns used to build velocity / aggregation features
VELOCITY_GROUP_KEYS = [
    "card1",          # card issuer ID — proxy for a unique card
    "card2",
    "addr1",          # billing region
    "P_emaildomain",  # purchaser email domain
]

# Categorical columns to label-encode (low-to-medium cardinality)
CATEGORICAL_COLS = [
    "ProductCD",
    "card4",           # Visa / Mastercard / etc.
    "card6",           # credit / debit
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
]


# ─── Spark Session ────────────────────────────────────────────────────────────

def get_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("FraudDetection-FeatureEngineering")
        .config("spark.sql.shuffle.partitions", "8")   # tune for cluster
        .config("spark.driver.memory", "6g")
        .getOrCreate()
    )


# ─── 1. Load ──────────────────────────────────────────────────────────────────

def load_data(spark: SparkSession, input_dir: str) -> tuple[DataFrame, DataFrame]:
    """Load transaction and identity parquet files."""
    txn_path = str(Path(input_dir) / "train_transaction")
    id_path = str(Path(input_dir) / "train_identity")

    logger.info(f"Loading transactions from {txn_path}")
    df_txn = spark.read.parquet(txn_path)

    logger.info(f"Loading identity from {id_path}")
    df_id = spark.read.parquet(id_path)

    logger.info(f"Transactions: {df_txn.count():,} rows | Identity: {df_id.count():,} rows")
    return df_txn, df_id


# ─── 2. Join ──────────────────────────────────────────────────────────────────

def join_tables(df_txn: DataFrame, df_id: DataFrame) -> DataFrame:
    """
    Left join: keep all transactions; identity rows only exist for ~24% of transactions.
    Missing identity fields will be null after join — handled in null-filling step.
    """
    logger.info("Joining transaction and identity tables...")
    df = df_txn.join(df_id, on=JOIN_KEY, how="left")
    logger.info(f"Joined shape: {df.count():,} rows | {len(df.columns)} columns")
    return df


# ─── 3. Drop High-Null Columns ────────────────────────────────────────────────

def drop_high_null_columns(df: DataFrame, threshold: float = MAX_NULL_RATIO) -> DataFrame:
    """
    Drops columns where the fraction of nulls exceeds `threshold`.
    Many V* features in IEEE-CIS have >90% nulls and add noise without value.
    """
    total = df.count()
    null_fracs = {
        col: df.filter(F.col(col).isNull()).count() / total
        for col in df.columns
        if col not in [JOIN_KEY, TARGET_COL]
    }
    cols_to_drop = [col for col, frac in null_fracs.items() if frac > threshold]
    logger.info(f"Dropping {len(cols_to_drop)} columns with >{threshold*100:.0f}% nulls: {cols_to_drop[:10]}...")
    return df.drop(*cols_to_drop)


# ─── 4. Velocity / Aggregation Features ──────────────────────────────────────

def add_velocity_features(df: DataFrame) -> DataFrame:
    """
    Computes rolling transaction count and total amount per grouping key
    over a lookback window (ordered by TransactionDT).

    These features capture: 'this card has made 5 transactions in the last hour' —
    a key signal for fraud detection.

    Note: True time-windowed aggregations in PySpark require rangeBetween with
    timestamps. Here we use row-based windows as a proxy for local dev.
    In production on a cluster, convert TransactionDT (seconds offset) to a real
    timestamp and use rangeBetween.
    """
    logger.info("Adding velocity features...")

    for key in VELOCITY_GROUP_KEYS:
        if key not in df.columns:
            continue

        # Window: all previous rows for same card/user, ordered by transaction time
        w = Window.partitionBy(key).orderBy("TransactionDT").rowsBetween(Window.unboundedPreceding, -1)

        # Rolling count — number of prior transactions by this entity
        count_col = f"velocity_count_{key}"
        df = df.withColumn(count_col, F.count("TransactionAmt").over(w).cast(DoubleType()))

        # Rolling sum — total spend by this entity so far
        sum_col = f"velocity_sum_{key}"
        df = df.withColumn(sum_col, F.sum("TransactionAmt").over(w).cast(DoubleType()))

        # Rolling mean spend
        mean_col = f"velocity_mean_{key}"
        df = df.withColumn(mean_col, F.mean("TransactionAmt").over(w).cast(DoubleType()))

        # Ratio: current transaction vs rolling mean (anomaly signal)
        ratio_col = f"velocity_ratio_{key}"
        df = df.withColumn(
            ratio_col,
            F.when(F.col(mean_col) > 0, F.col("TransactionAmt") / F.col(mean_col)).otherwise(1.0)
        )

    logger.info("Velocity features added.")
    return df


# ─── 5. Time-Based Features ───────────────────────────────────────────────────

def add_time_features(df: DataFrame) -> DataFrame:
    """
    TransactionDT is seconds elapsed from a reference point (not a real timestamp).
    Extract hour-of-day and day-of-week proxies — fraud rates vary by time of day.
    """
    logger.info("Adding time-based features...")
    seconds_in_day = 86400
    seconds_in_week = 604800

    df = df.withColumn("txn_hour_of_day", (F.col("TransactionDT") % seconds_in_day / 3600).cast(DoubleType()))
    df = df.withColumn("txn_day_of_week", (F.col("TransactionDT") % seconds_in_week / seconds_in_day).cast(DoubleType()))

    # Flag: is the transaction happening at night? (midnight to 6am)
    df = df.withColumn("is_night_txn", (F.col("txn_hour_of_day") < 6).cast(DoubleType()))

    return df


# ─── 6. Frequency Encoding for Categoricals ──────────────────────────────────

def frequency_encode(df: DataFrame, cols: list[str]) -> DataFrame:
    """
    Replaces each categorical value with its frequency in the training set.
    This is a simple encoding that handles high-cardinality categoricals without
    expanding dimensionality (unlike one-hot encoding).

    e.g., 'gmail.com' appears 50,000 times → encoded as 50000.0
    """
    logger.info(f"Frequency encoding columns: {cols}")
    for col in cols:
        if col not in df.columns:
            continue
        freq_map = df.groupBy(col).count().withColumnRenamed("count", f"{col}_freq")
        df = df.join(freq_map, on=col, how="left").drop(col)

    return df


# ─── 7. Fill Nulls ────────────────────────────────────────────────────────────

def fill_nulls(df: DataFrame) -> DataFrame:
    """
    Fill remaining nulls:
    - Numeric columns: fill with -999 (signals 'missing' to tree models)
    - String columns: fill with 'unknown'

    Note: XGBoost / LightGBM can handle NaN natively, but explicit filling
    makes the pipeline consistent across all model types.
    """
    logger.info("Filling null values...")
    from pyspark.sql.types import StringType, NumericType

    for field in df.schema.fields:
        if field.name in [JOIN_KEY, TARGET_COL]:
            continue
        if isinstance(field.dataType, StringType):
            df = df.fillna({field.name: "unknown"})
        elif isinstance(field.dataType, (NumericType,)):
            # -999 is a sentinel — tree-based models will learn to split on it
            df = df.fillna({field.name: -999.0})

    return df


# ─── 8. Cast Target ───────────────────────────────────────────────────────────

def prepare_target(df: DataFrame) -> DataFrame:
    """Ensure target column is integer (0 or 1)."""
    if TARGET_COL in df.columns:
        df = df.withColumn(TARGET_COL, F.col(TARGET_COL).cast("int"))
    return df


# ─── Pipeline Orchestration ───────────────────────────────────────────────────

def run_feature_engineering(input_dir: str, output_dir: str):
    spark = get_spark()

    # Step 1: Load
    df_txn, df_id = load_data(spark, input_dir)

    # Step 2: Join
    df = join_tables(df_txn, df_id)

    # Step 3: Drop noisy columns
    df = drop_high_null_columns(df)

    # Step 4: Velocity features
    df = add_velocity_features(df)

    # Step 5: Time features
    df = add_time_features(df)

    # Step 6: Frequency encode categoricals
    df = frequency_encode(df, CATEGORICAL_COLS)

    # Step 7: Fill nulls
    df = fill_nulls(df)

    # Step 8: Cast target
    df = prepare_target(df)

    # Log class distribution before writing
    if TARGET_COL in df.columns:
        dist = df.groupBy(TARGET_COL).count().collect()
        for row in dist:
            logger.info(f"Class {row[TARGET_COL]}: {row['count']:,} samples")

    # Write output
    output_path = str(Path(output_dir) / "train_features")
    logger.info(f"Writing feature set to {output_path}")
    df.write.mode("overwrite").parquet(output_path)
    logger.info(f"Done. Final shape: {df.count():,} rows | {len(df.columns)} columns")

    spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./data/parquet", help="Path to raw parquet files")
    parser.add_argument("--output_dir", default="./data/features", help="Path to write engineered features")
    args = parser.parse_args()
    run_feature_engineering(args.input_dir, args.output_dir)
