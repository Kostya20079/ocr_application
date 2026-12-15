"""Download the Kaggle OCR dataset for TensorFlow CNN training.

Usage:
    python scripts/download_tf_dataset.py
    python scripts/download_tf_dataset.py --dataset msharathgowda/ocr-dataset --output-dir data/dataset
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

DEFAULT_KAGGLE_DATASET = "msharathgowda/ocr-dataset"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "dataset"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def download_dataset(
    dataset_slug: str = DEFAULT_KAGGLE_DATASET,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Downloads the Kaggle dataset via kagglehub into `output_dir` and returns its local path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KAGGLEHUB_CACHE", str(output_dir))

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is required to download the dataset. Install training dependencies: pip install -r requirements-train.txt"
        ) from exc

    logger.info("Downloading Kaggle dataset '%s' into %s...", dataset_slug, output_dir)
    path = Path(kagglehub.dataset_download(dataset_slug))
    logger.info("Dataset ready at: %s", path)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the Kaggle OCR dataset for TensorFlow training.")
    parser.add_argument(
        "--dataset",
        default=DEFAULT_KAGGLE_DATASET,
        help=f"Kaggle dataset slug (default: {DEFAULT_KAGGLE_DATASET}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Target cache directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    download_dataset(dataset_slug=args.dataset, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
