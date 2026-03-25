"""
ingest.py
---------
Handles raw data ingestion from local filesystem or Azure Data Lake Storage (ADLS Gen2)
into the raw zone. For local dev, reads from ./data/raw/. In production, reads from ADLS.

Usage:
    python ingest.py --source local --data_dir ./data/raw
    python ingest.py --source adls --storage_account <name> --container fraud-detection
"""

import argparse
import logging
import os
from pathlib import Path

from pyspark.sql import SparkSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def get_spark_session(app_name: str = "FraudDetection-Ingest") -> SparkSession:
    """
    Creates a SparkSession.
    - Locally: runs in local mode
    - On Databricks / Azure Synapse: cluster session is already available via spark variable
    """
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")      # lower for local dev; increase for cluster
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def ingest_csv(spark: SparkSession, path: str, name: str):
    """Reads a CSV file into a Spark DataFrame and logs basic stats."""
    logger.info(f"Reading {name} from {path}")
    df = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )
    logger.info(f"{name}: {df.count():,} rows | {len(df.columns)} columns")
    return df


def write_parquet(df, output_path: str, name: str, partition_col: str = None):
    """
    Writes DataFrame to Parquet (columnar format — much faster for downstream reads).
    Partitioning by a column (e.g., date) enables partition pruning in queries.
    """
    writer = df.write.mode("overwrite")
    if partition_col and partition_col in df.columns:
        writer = writer.partitionBy(partition_col)
    writer.parquet(output_path)
    logger.info(f"Written {name} to {output_path}")


def run_ingestion(source: str, data_dir: str, output_dir: str):
    spark = get_spark_session()

    files = {
        "train_transaction": "train_transaction.csv",
        "train_identity": "train_identity.csv",
        "test_transaction": "test_transaction.csv",
        "test_identity": "test_identity.csv",
    }

    for name, filename in files.items():
        if source == "local":
            input_path = str(Path(data_dir) / filename)
        elif source == "adls":
            # ADLS Gen2 path format: abfss://container@storageaccount.dfs.core.windows.net/path
            storage_account = os.environ["AZURE_STORAGE_ACCOUNT"]
            container = os.environ.get("AZURE_CONTAINER", "fraud-detection")
            input_path = f"abfss://{container}@{storage_account}.dfs.core.windows.net/raw/ieee-cis/{filename}"
        else:
            raise ValueError(f"Unknown source: {source}")

        if not Path(input_path).exists() and source == "local":
            logger.warning(f"File not found: {input_path} — skipping")
            continue

        df = ingest_csv(spark, input_path, name)
        output_path = str(Path(output_dir) / name)
        write_parquet(df, output_path, name)

    logger.info("Ingestion complete.")
    spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["local", "adls"], default="local")
    parser.add_argument("--data_dir", default="./data/raw")
    parser.add_argument("--output_dir", default="./data/parquet")
    args = parser.parse_args()
    run_ingestion(args.source, args.data_dir, args.output_dir)
