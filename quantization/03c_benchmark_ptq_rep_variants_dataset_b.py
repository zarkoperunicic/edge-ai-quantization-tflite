from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

from project_paths import resolve_dataset
from ptq_int8_utils import (
    DEFAULT_REP_SAMPLES,
    canonical_int8_full_ptq_path,
    explicit_int8_full_ptq_path,
)


DEFAULT_REP_SWEEP = (50, 100, DEFAULT_REP_SAMPLES, 500)
DEFAULT_NUM_THREADS = 4
DEFAULT_WARMUP = 50
DEFAULT_RUNS = 500
JSON_PREFIX = "JSON_RESULT:"


@dataclass
class BenchmarkRow:
    run_index: int
    rep_samples: int
    model_name: str
    model_path: str
    model_size_mb: float
    latency_avg_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    peak_ram_mb: float
    accuracy: float
    sample_count: int


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark already-converted Dataset B INT8 full PTQ representative-set variants in isolated processes."
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--rep-samples",
        nargs="+",
        type=int,
        default=list(DEFAULT_REP_SWEEP),
        help=f"Representative sample counts. Default: {' '.join(str(x) for x in DEFAULT_REP_SWEEP)}.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=5,
        help="Number of benchmark runs. Default: 5.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_NUM_THREADS,
        help=f"TFLite interpreter thread count. Default: {DEFAULT_NUM_THREADS}.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Warmup iterations per model. Default: {DEFAULT_WARMUP}.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Measured inference runs per model. Default: {DEFAULT_RUNS}.",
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
        default=Path("benchmark_results") / "ptq_rep_sensitivity_dataset_b",
        help="Directory for raw run logs and summary CSV files.",
    )
    parser.add_argument("--run-index", type=int, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def model_name_for_rep(rep_samples: int) -> str:
    return f"INT8_FULL_PTQ_REP{rep_samples}"


def resolve_model_path(cfg, rep_samples: int) -> Path:
    explicit_path = explicit_int8_full_ptq_path(cfg.tflite_dir, cfg.run_name, rep_samples)
    if explicit_path.exists():
        return explicit_path

    if rep_samples == DEFAULT_REP_SAMPLES:
        canonical_path = canonical_int8_full_ptq_path(cfg.tflite_dir, cfg.run_name)
        if canonical_path.exists():
            return canonical_path

    raise FileNotFoundError(
        f"Missing TFLite model for REP_SAMPLES={rep_samples}. "
        f"Expected {explicit_path}."
    )


def run_worker(rep_samples: int, args) -> tuple[str, BenchmarkRow]:
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        "--rep-samples",
        str(rep_samples),
        "--num-threads",
        str(args.num_threads),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
    ]
    if args.max_test_samples is not None:
        cmd.extend(["--max-test-samples", str(args.max_test_samples)])
    if args.run_index is not None:
        cmd.extend(["--run-index", str(args.run_index)])

    try:
        completed = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Worker failed for REP_SAMPLES={rep_samples}.\n"
            f"STDOUT:\n{exc.stdout}\n"
            f"STDERR:\n{exc.stderr}"
        ) from exc

    stdout_lines = completed.stdout.splitlines()
    json_line = next((line for line in reversed(stdout_lines) if line.startswith(JSON_PREFIX)), None)
    if json_line is None:
        raise RuntimeError(f"Worker output missing {JSON_PREFIX} line for REP_SAMPLES={rep_samples}.")

    payload = json.loads(json_line[len(JSON_PREFIX):].strip())
    row = BenchmarkRow(**payload)
    human_output = "\n".join(line for line in stdout_lines if not line.startswith(JSON_PREFIX)).strip()
    return human_output, row


def write_csv(rows: list[dict], output_path: Path) -> None:
    if not rows:
        return

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def worker_main(args) -> int:
    from tflite_benchmark_utils import (
        benchmark_latency_and_ram,
        evaluate_accuracy,
        list_images_with_labels,
        load_image_uint8_like_keras,
        make_interpreter,
        mb,
    )

    rep_samples = args.rep_samples[0]
    cfg = resolve_dataset("B")
    class_names, items = list_images_with_labels(cfg.test_dir)
    if not items:
        raise RuntimeError(f"No test images found in {cfg.test_dir}")

    model_path = resolve_model_path(cfg, rep_samples)
    sample_img_path, _ = items[0]
    sample_input = load_image_uint8_like_keras(sample_img_path)

    interp = make_interpreter(model_path, num_threads=args.num_threads)
    latency_avg_ms, latency_p50_ms, latency_p95_ms, peak_ram_mb = benchmark_latency_and_ram(
        interp,
        sample_input,
        warmup=args.warmup,
        runs=args.runs,
    )

    interp_acc = make_interpreter(model_path, num_threads=args.num_threads)
    accuracy, sample_count = evaluate_accuracy(
        interp_acc,
        items,
        image_loader=load_image_uint8_like_keras,
        max_test_samples=args.max_test_samples,
    )

    model_name = model_name_for_rep(rep_samples)
    print("==============================")
    print(f"MODEL: {model_name}")
    print(f"Path : {model_path}")
    print(f"Size : {mb(model_path):.2f} MB")
    print(f"Latency avg : {latency_avg_ms:.2f} ms")
    print(f"Latency p50 : {latency_p50_ms:.2f} ms")
    print(f"Latency p95 : {latency_p95_ms:.2f} ms")
    print(f"RAM peak    : {peak_ram_mb:.1f} MB (RSS)")
    print(f"Test accuracy: {accuracy:.4f}  (N={sample_count})")

    row = BenchmarkRow(
        run_index=args.run_index or 0,
        rep_samples=rep_samples,
        model_name=model_name,
        model_path=str(model_path),
        model_size_mb=mb(model_path),
        latency_avg_ms=latency_avg_ms,
        latency_p50_ms=latency_p50_ms,
        latency_p95_ms=latency_p95_ms,
        peak_ram_mb=peak_ram_mb,
        accuracy=accuracy,
        sample_count=sample_count,
    )
    print(f"{JSON_PREFIX} {json.dumps(asdict(row), ensure_ascii=True)}")
    return 0


def aggregate_rows(rows: list[BenchmarkRow]) -> list[dict]:
    grouped: dict[int, list[BenchmarkRow]] = defaultdict(list)
    for row in rows:
        grouped[row.rep_samples].append(row)

    summary_rows = []
    for rep_samples in sorted(grouped):
        group = grouped[rep_samples]
        summary_rows.append(
            {
                "rep_samples": rep_samples,
                "runs": len(group),
                "accuracy_mean": sum(item.accuracy for item in group) / len(group),
                "latency_p50_ms_mean": sum(item.latency_p50_ms for item in group) / len(group),
                "latency_p95_ms_mean": sum(item.latency_p95_ms for item in group) / len(group),
                "peak_ram_mb_mean": sum(item.peak_ram_mb for item in group) / len(group),
                "model_size_mb_mean": sum(item.model_size_mb for item in group) / len(group),
                "sample_count": group[0].sample_count,
                "model_path": group[0].model_path,
            }
        )
    return summary_rows


def orchestrator_main(args) -> int:
    if any(rep_samples <= 0 for rep_samples in args.rep_samples):
        raise ValueError("All --rep-samples values must be positive integers.")
    if args.repetitions <= 0:
        raise ValueError("--repetitions must be positive.")

    cfg = resolve_dataset("B")
    class_names = sorted([path.name for path in cfg.test_dir.iterdir() if path.is_dir()])
    test_samples = sum(
        1
        for class_name in class_names
        for path in (cfg.test_dir / class_name).rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[BenchmarkRow] = []

    for run_index in range(1, args.repetitions + 1):
        args.run_index = run_index
        log_path = args.output_dir / f"benchmark_dataset_b_ptq_rep_sensitivity_run_{run_index}.txt"
        sections = [
            "Dataset: B",
            f"Split root: {cfg.split_root}",
            f"Classes: {class_names}",
            f"Test samples: {test_samples if args.max_test_samples is None else min(test_samples, args.max_test_samples)}",
        ]

        print(f"Starting run {run_index}/{args.repetitions}")
        for rep_samples in args.rep_samples:
            worker_output, row = run_worker(rep_samples, args)
            sections.append("")
            sections.append(worker_output)
            all_rows.append(row)
            print(f"  finished REP_SAMPLES={rep_samples}")

        sections.append("")
        sections.append("Done.")
        log_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
        print(f"Saved raw run log: {log_path}")

    raw_csv_path = args.output_dir / "dataset_b_ptq_rep_sensitivity_runs.csv"
    summary_csv_path = args.output_dir / "dataset_b_ptq_rep_sensitivity_summary.csv"
    write_csv([asdict(row) for row in all_rows], raw_csv_path)
    write_csv(aggregate_rows(all_rows), summary_csv_path)
    print(f"Saved raw CSV: {raw_csv_path}")
    print(f"Saved summary CSV: {summary_csv_path}")
    return 0


def main():
    args = parse_args()
    if args.worker:
        raise SystemExit(worker_main(args))
    raise SystemExit(orchestrator_main(args))


if __name__ == "__main__":
    main()
