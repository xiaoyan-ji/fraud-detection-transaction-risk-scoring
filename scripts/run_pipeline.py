#!/usr/bin/env python3
"""Run the full fraud detection and risk scoring pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_risk.config import SAMPLE_SIZE_DEFAULT  # noqa: E402
from fraud_risk.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train fraud models and generate risk scoring outputs."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=SAMPLE_SIZE_DEFAULT,
        help=f"Number of rows to sample (default: {SAMPLE_SIZE_DEFAULT}).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the full dataset instead of sampling.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional override for the raw CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_size = None if args.full else args.sample_size

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Sample size: {'full dataset' if sample_size is None else sample_size}")

    results = run_pipeline(
        sample_size=sample_size,
        project_root=PROJECT_ROOT,
        data_path=args.data_path,
    )

    print(f"Working rows: {results['sample_rows']:,}")
    print(f"Best model: {results['best_model']}")
    print("\nModel performance:")
    print(results["model_performance"].to_string(index=False))
    print(f"\nOutputs written to: {results['paths'].output_dir}")


if __name__ == "__main__":
    main()
