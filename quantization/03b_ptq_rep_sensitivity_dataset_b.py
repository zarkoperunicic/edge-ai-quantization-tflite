from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, asdict
from pathlib import Path

from project_paths import resolve_dataset
from ptq_int8_utils import (
    DEFAULT_REP_SAMPLES,
    canonical_int8_full_ptq_path,
    convert_savedmodel_to_int8_full_ptq,
    explicit_int8_full_ptq_path,
)
from tflite_benchmark_utils import (
    evaluate_accuracy,
    list_images_with_labels,
    load_image_uint8_like_keras,
    make_interpreter,
    mb,
)


DEFAULT_REP_SWEEP = (50, 100, DEFAULT_REP_SAMPLES, 500)
DEFAULT_NUM_THREADS = 4


@dataclass
class SweepResult:
    rep_samples: int
    accuracy: float
    delta_accuracy_pp: float
    model_size_mb: float
    model_path: str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate INT8 full PTQ representative-set variants and evaluate accuracy for Dataset B."
    )
    parser.add_argument(
        "--rep-samples",
        nargs="+",
        type=int,
        default=list(DEFAULT_REP_SWEEP),
        help=f"Representative sample counts. Default: {' '.join(str(x) for x in DEFAULT_REP_SWEEP)}.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_NUM_THREADS,
        help=f"TFLite interpreter thread count used for accuracy evaluation. Default: {DEFAULT_NUM_THREADS}.",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=None,
        help="Optional cap on test samples for a quick dry run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Default: artifacts/dataset_b/ptq_rep_sensitivity.",
    )
    parser.add_argument(
        "--skip-convert",
        action="store_true",
        help="Reuse existing rep-specific TFLite files if they already exist.",
    )
    return parser.parse_args()


def resolve_existing_variant_path(cfg, rep_samples: int) -> Path | None:
    explicit_path = explicit_int8_full_ptq_path(cfg.tflite_dir, cfg.run_name, rep_samples)
    if explicit_path.exists():
        return explicit_path

    if rep_samples == DEFAULT_REP_SAMPLES:
        canonical_path = canonical_int8_full_ptq_path(cfg.tflite_dir, cfg.run_name)
        if canonical_path.exists():
            return canonical_path

    return None


def convert_variant(cfg, rep_samples: int) -> Path:
    savedmodel_dir = cfg.artifacts_dir / f"{cfg.run_name}_baseline_fp32_infer_savedmodel"
    model_path = explicit_int8_full_ptq_path(cfg.tflite_dir, cfg.run_name, rep_samples)
    model_bytes = convert_savedmodel_to_int8_full_ptq(
        savedmodel_dir,
        cfg.train_dir,
        rep_samples=rep_samples,
    )
    model_path.write_bytes(model_bytes)

    if rep_samples == DEFAULT_REP_SAMPLES:
        canonical_path = canonical_int8_full_ptq_path(cfg.tflite_dir, cfg.run_name)
        canonical_path.write_bytes(model_bytes)

    return model_path


def measure_accuracy(model_path: Path, items, *, num_threads: int, max_test_samples: int | None) -> tuple[float, int]:
    interp = make_interpreter(model_path, num_threads=num_threads)
    return evaluate_accuracy(
        interp,
        items,
        image_loader=load_image_uint8_like_keras,
        max_test_samples=max_test_samples,
    )


def write_summary_csv(rows: list[SweepResult], output_path: Path) -> None:
    fieldnames = list(asdict(rows[0]).keys()) if rows else list(SweepResult.__dataclass_fields__.keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main():
    args = parse_args()
    if any(rep_samples <= 0 for rep_samples in args.rep_samples):
        raise ValueError("All --rep-samples values must be positive integers.")

    cfg = resolve_dataset("B")
    output_dir = args.output_dir or (cfg.artifacts_dir / "ptq_rep_sensitivity")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.tflite_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = cfg.tflite_dir / f"{cfg.run_name}_baseline_fp32.tflite"
    if not fp32_path.exists():
        raise FileNotFoundError(
            f"Missing FP32 TFLite baseline at {fp32_path}. Generate it before running the sweep."
        )

    class_names, items = list_images_with_labels(cfg.test_dir)
    if not items:
        raise RuntimeError(f"No test images found in {cfg.test_dir}")

    baseline_acc, baseline_n = measure_accuracy(
        fp32_path,
        items,
        num_threads=args.num_threads,
        max_test_samples=args.max_test_samples,
    )

    print("Dataset: B")
    print("Split root:", cfg.split_root)
    print("Classes:", class_names)
    print("Test samples:", baseline_n)
    print("FP32 baseline:", fp32_path)
    print(f"FP32 accuracy: {baseline_acc:.4f}")

    results: list[SweepResult] = []
    for rep_samples in args.rep_samples:
        existing_path = resolve_existing_variant_path(cfg, rep_samples)
        if args.skip_convert and existing_path is not None:
            print("\n==============================")
            print(f"REP_SAMPLES: {rep_samples}")
            print("Conversion: skipped, using existing TFLite file.")
            model_path = existing_path
        else:
            print("\n==============================")
            print(f"REP_SAMPLES: {rep_samples}")
            print("Conversion: running INT8 full PTQ export.")
            model_path = convert_variant(cfg, rep_samples)

        accuracy, evaluated_n = measure_accuracy(
            model_path,
            items,
            num_threads=args.num_threads,
            max_test_samples=args.max_test_samples,
        )
        delta_accuracy_pp = (accuracy - baseline_acc) * 100.0

        print(f"Model path      : {model_path}")
        print(f"Model size      : {mb(model_path):.2f} MB")
        print(f"Accuracy        : {accuracy:.4f} (N={evaluated_n})")
        print(f"Delta acc vs FP32: {delta_accuracy_pp:+.2f} pp")
        print("Latency/RAM     : intentionally omitted here; run benchmark-only script separately.")

        results.append(
            SweepResult(
                rep_samples=rep_samples,
                accuracy=accuracy,
                delta_accuracy_pp=delta_accuracy_pp,
                model_size_mb=mb(model_path),
                model_path=str(model_path),
            )
        )

    summary_path = output_dir / "dataset_b_int8_full_ptq_rep_sensitivity_accuracy.csv"
    write_summary_csv(results, summary_path)
    print("\nSaved summary:", summary_path)


if __name__ == "__main__":
    main()
