"""End-to-end CLI runner for ingestion, preprocessing, training, threshold tuning, and evaluation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipelines.ingestion.ingest_external import ingest_external_eval
from pipelines.ingestion.ingest_ham10000 import ingest_ham10000
from pipelines.preprocessing.build_splits import build_splits
from pipelines.training.evaluate import evaluate
from pipelines.training.threshold_tuning import tune_thresholds
from pipelines.training.train import finetune, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Skin Cancer Detection ML Pipeline Runner")
    parser.add_argument(
        "--stage",
        choices=["ingest", "preprocess", "train", "finetune", "tune_thresholds", "evaluate", "all"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--data-config",
        default="configs/data_config.yaml",
        help="Path to data configuration YAML.",
    )
    parser.add_argument(
        "--train-config",
        default="configs/train_config.yaml",
        help="Path to training configuration YAML.",
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Skip Stage 2 imbalance-aware fine-tuning during the train stage.",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Do not write preprocessed images to data/processed/ (read raw paths directly).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.stage in ("ingest", "all"):
        ingest_ham10000(args.data_config)
        ingest_external_eval(args.data_config)

    if args.stage in ("preprocess", "all"):
        build_splits(args.data_config, materialize_images=not args.skip_materialize)

    checkpoint_path = "models/checkpoints/best_model.pth"
    thresholds_path = "models/checkpoints/thresholds.json"

    if args.stage in ("train", "all"):
        checkpoint_path = str(
            train(
                args.data_config,
                args.train_config,
                run_finetune=False if args.skip_finetune else None,
            )
        )

    if args.stage == "finetune":
        checkpoint_path = str(finetune(args.data_config, args.train_config))

    if args.stage in ("tune_thresholds", "all"):
        thresholds_path = str(
            tune_thresholds(
                checkpoint_path=checkpoint_path,
                data_config_path=args.data_config,
                train_config_path=args.train_config,
            )
        )

    if args.stage in ("evaluate", "all"):
        evaluate(
            checkpoint_path=checkpoint_path,
            data_config_path=args.data_config,
            thresholds_path=thresholds_path,
        )


if __name__ == "__main__":
    main()
