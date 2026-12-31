from __future__ import annotations

import argparse
from pathlib import Path

from project_paths import resolve_dataset
from ptq_int8_utils import (
    DEFAULT_REP_SAMPLES,
    canonical_int8_full_ptq_path,
    convert_savedmodel_to_int8_full_ptq,
    explicit_int8_full_ptq_path,
)


def mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert inference SavedModel to INT8 full PTQ TFLite."
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset code (A or B). Defaults to GRAPE_DATASET or A.",
    )
    parser.add_argument(
        "--rep-samples",
        type=int,
        default=DEFAULT_REP_SAMPLES,
        help=f"Representative sample count. Default: {DEFAULT_REP_SAMPLES}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output path. Default writes canonical INT8 PTQ filename.",
    )
    parser.add_argument(
        "--write-rep-copy",
        action="store_true",
        help="Force saving an explicit _repN copy when the main output path already matches it.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = resolve_dataset(args.dataset)
    savedmodel_dir = cfg.artifacts_dir / f"{cfg.run_name}_baseline_fp32_infer_savedmodel"
    tflite_dir = cfg.tflite_dir
    tflite_dir.mkdir(parents=True, exist_ok=True)

    output_path = args.output or canonical_int8_full_ptq_path(tflite_dir, cfg.run_name)
    rep_copy_path = explicit_int8_full_ptq_path(tflite_dir, cfg.run_name, args.rep_samples)

    tflite_bytes = convert_savedmodel_to_int8_full_ptq(
        savedmodel_dir,
        cfg.train_dir,
        rep_samples=args.rep_samples,
    )

    output_path.write_bytes(tflite_bytes)
    saved_paths = [output_path]

    should_write_rep_copy = args.write_rep_copy or output_path != rep_copy_path
    if should_write_rep_copy:
        rep_copy_path.write_bytes(tflite_bytes)
        if rep_copy_path != output_path:
            saved_paths.append(rep_copy_path)

    print("Dataset:", cfg.code)
    print("Representative samples:", args.rep_samples)
    for path in saved_paths:
        print("Saved:", path.resolve(), f"({mb(path):.2f} MB)")


if __name__ == "__main__":
    main()
