# Fraud Detection MLOps Baseline

This repository contains a baseline fraud detection workflow with four stages:

1. Data ingestion with PySpark
2. Feature engineering with PySpark
3. Model training with scikit-learn + XGBoost
4. Model serving with FastAPI
5. Drift monitoring using PSI

## Project Layout

- configs/config.yaml: runtime configuration
- data_engineering/ingest.py: ingest raw CSV and write parquet
- data_engineering/feature_engineering.py: engineer training features
- training/train.py: train model pipeline and save artifacts
- serving/app.py: prediction API
- monitoring/drift_monitor.py: PSI-based drift checks

## Quickstart

Install dependencies:

```bash
pip install -r requirements.txt
```

Run ingestion:

```bash
python data_engineering/ingest.py --source local --data_dir ./data/raw --output_dir ./data/parquet
```

Run feature engineering:

```bash
python data_engineering/feature_engineering.py --input_dir ./data/parquet --output_dir ./data/features
```

Train the model:

```bash
python training/train.py --config configs/config.yaml
```

Start API server:

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

Check drift between two feature snapshots:

```bash
python monitoring/drift_monitor.py --reference ./data/features/train_features --current ./data/features/current_features
```

## Notes

- Update configs/config.yaml with real Azure and MLflow values.
- The model artifact is written to the path defined by azure.model_path.
- The API expects a JSON payload with a single features object.
