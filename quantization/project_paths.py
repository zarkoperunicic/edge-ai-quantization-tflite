from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DatasetConfig:
    code: str
    run_name: str
    split_root: Path
    train_dir: Path
    val_dir: Path
    test_dir: Path
    artifacts_dir: Path
    tflite_dir: Path


DATASET_SPLITS = {
    "A": ROOT / "SPLIT_kaggle_clean_70_15_15_seed42",
    "B": ROOT / "SPLIT_mendeley_clean_70_15_15_seed42",
}

RUN_NAMES = {
    "A": "dataset_a",
    "B": "dataset_b",
}


def resolve_dataset(dataset: str | None = None) -> DatasetConfig:
    code = (dataset or os.environ.get("GRAPE_DATASET", "A")).strip().upper()
    if code not in DATASET_SPLITS:
        raise ValueError(
            f"Unsupported dataset '{code}'. Use 'A' or 'B' via argument or GRAPE_DATASET."
        )

    split_root = DATASET_SPLITS[code]
    run_name = RUN_NAMES[code]

    config = DatasetConfig(
        code=code,
        run_name=run_name,
        split_root=split_root,
        train_dir=split_root / "train",
        val_dir=split_root / "val",
        test_dir=split_root / "test",
        artifacts_dir=ROOT / "artifacts" / run_name,
        tflite_dir=ROOT / "artifacts" / run_name / "tflite",
    )
    validate_split_dirs(config)
    return config


def validate_split_dirs(config: DatasetConfig) -> None:
    required_dirs = {
        "split_root": config.split_root,
        "train_dir": config.train_dir,
        "val_dir": config.val_dir,
        "test_dir": config.test_dir,
    }
    missing = [f"{name}={path}" for name, path in required_dirs.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing dataset directories for "
            f"dataset {config.code}: {', '.join(missing)}"
        )
