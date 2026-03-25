from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from common.config import load_config

try:
    import mlflow
except Exception:  # pragma: no cover
    mlflow = None


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _read_feature_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature data not found: {path}")
    return pd.read_parquet(path)


def _build_pipeline(scale_pos_weight: float, model_params: dict) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=-999.0)),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, make_column_selector("number")),
            ("cat", categorical_transformer, make_column_selector("object")),
        ],
        remainder="drop",
    )

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
        n_estimators=model_params.get("n_estimators", 500),
        max_depth=model_params.get("max_depth", 6),
        learning_rate=model_params.get("learning_rate", 0.05),
        subsample=model_params.get("subsample", 0.8),
        colsample_bytree=model_params.get("colsample_bytree", 0.8),
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def make_column_selector(kind: str):
    def _selector(df: pd.DataFrame):
        if kind == "number":
            return df.select_dtypes(include=[np.number]).columns.tolist()
        return df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

    return _selector


def train(config_path: str = "configs/config.yaml") -> None:
    config = load_config(config_path)

    target_col = config["data"]["target_column"]
    test_size = float(config["training"]["test_size"])
    random_state = int(config["training"]["random_state"])
    scale_pos_weight = float(config["training"]["scale_pos_weight"])
    model_params = dict(config["training"].get("model_params", {}))

    feature_path = Path("data/features/train_features")
    df = _read_feature_table(feature_path)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in feature table")

    y = df[target_col].astype(int)
    x = df.drop(columns=[target_col])

    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    logger.info("Training rows: %s | Validation rows: %s", len(x_train), len(x_valid))

    pipeline = _build_pipeline(scale_pos_weight=scale_pos_weight, model_params=model_params)
    pipeline.fit(x_train, y_train)

    valid_prob = pipeline.predict_proba(x_valid)[:, 1]

    metrics = {
        "roc_auc": float(roc_auc_score(y_valid, valid_prob)),
        "average_precision": float(average_precision_score(y_valid, valid_prob)),
        "samples_train": int(len(x_train)),
        "samples_valid": int(len(x_valid)),
        "target_positive_rate": float(y.mean()),
    }

    logger.info("Validation ROC-AUC: %.4f", metrics["roc_auc"])
    logger.info("Validation PR-AUC: %.4f", metrics["average_precision"])

    model_dir = Path(config["azure"]["model_path"])
    model_dir.mkdir(parents=True, exist_ok=True)

    model_file = model_dir / "fraud_pipeline.joblib"
    metadata_file = model_dir / "model_metadata.json"
    metrics_file = model_dir / "metrics.json"

    joblib.dump(pipeline, model_file)

    metadata = {
        "feature_columns": x.columns.tolist(),
        "target_column": target_col,
    }

    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    logger.info("Saved model to %s", model_file)
    logger.info("Saved metrics to %s", metrics_file)

    tracking_uri = str(config["mlflow"].get("tracking_uri", "")).strip()
    if mlflow and tracking_uri and tracking_uri != "azureml://...":
        experiment_name = config["mlflow"].get("experiment_name", "fraud-detection")
        model_name = config["mlflow"].get("model_name", "fraud-classifier")

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name="xgb-baseline"):
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(metrics_file))
            mlflow.log_artifact(str(metadata_file))
            mlflow.log_param("model_name", model_name)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

        logger.info("Logged run to MLflow experiment '%s'", experiment_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config")
    args = parser.parse_args()
    train(config_path=args.config)
