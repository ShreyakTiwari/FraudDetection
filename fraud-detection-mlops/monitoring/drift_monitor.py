from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Compute population stability index for one numeric feature."""
    ref = reference.dropna().astype(float)
    cur = current.dropna().astype(float)

    if ref.empty or cur.empty:
        return 0.0

    # Quantile bins from reference for stable comparison.
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))

    # If values are constant, no drift signal can be computed.
    if len(edges) < 2:
        return 0.0

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    ref_pct = np.where(ref_hist == 0, 1e-6, ref_hist / ref_hist.sum())
    cur_pct = np.where(cur_hist == 0, 1e-6, cur_hist / cur_hist.sum())

    psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(np.sum(psi_values))


def detect_drift(
    reference_path: str,
    current_path: str,
    config_path: str = "configs/config.yaml",
) -> dict:
    config = load_config(config_path)
    psi_threshold = float(config["monitoring"]["psi_threshold"])

    reference_df = pd.read_parquet(reference_path)
    current_df = pd.read_parquet(current_path)

    common_cols = sorted(set(reference_df.columns).intersection(current_df.columns))
    numeric_cols = [
        col for col in common_cols if pd.api.types.is_numeric_dtype(reference_df[col])
    ]

    results = []
    for col in numeric_cols:
        psi = calculate_psi(reference_df[col], current_df[col])
        results.append(
            {
                "feature": col,
                "psi": round(psi, 6),
                "drift_detected": psi >= psi_threshold,
            }
        )

    drifted = [r for r in results if r["drift_detected"]]

    summary = {
        "psi_threshold": psi_threshold,
        "features_evaluated": len(numeric_cols),
        "features_with_drift": len(drifted),
        "drift_features": [r["feature"] for r in drifted],
        "results": results,
    }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="Reference parquet dataset path")
    parser.add_argument("--current", required=True, help="Current parquet dataset path")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config")
    parser.add_argument("--output", default="monitoring/drift_report.json", help="Path to write report")
    args = parser.parse_args()

    summary = detect_drift(
        reference_path=args.reference,
        current_path=args.current,
        config_path=args.config,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("Features evaluated: %s", summary["features_evaluated"])
    logger.info("Features with drift: %s", summary["features_with_drift"])
    logger.info("Drift report written to %s", output_path)


if __name__ == "__main__":
    main()
